""" 
convert_bdd100k.py  —  Step 3 (Object-Oriented)
================================================
Converts BDD100K detection annotations + drivable-area masks into the
unified COCO-format dataset used by this project.

What it does
------------
1. Reads BDD100K detection JSON (det_train.json / det_val.json).
2. Remaps BDD100K categories to the four unified classes
   {car, truck, pedestrian, bicycle}. Drops all other categories.
3. Handles "ignored" regions — boxes marked with the BDD100K
   "ignore" attribute are written with iscrowd=1 so the COCO evaluator
   and loss functions can skip them.
4. Converts binary drivable-area masks:
     - Merges "direct" (ego lane) and "alternative" (adjacent drivable)
       into a single binary mask.
     - Resizes to TARGET_W × TARGET_H.
     - Saves as uint8 PNG (0 = not drivable, 255 = drivable).
5. Resizes images to TARGET_W × TARGET_H and saves as JPEG.
6. Writes:
     - data/processed/bdd100k/annotations/{split}.json  (COCO format)
     - data/processed/bdd100k/images/{split}/{name}.jpg  (resized)
     - data/processed/bdd100k/masks/{split}/{stem}_mask.png 

Usage
-----
    python convert_bdd100k_oop.py \
        --bdd_root    /data/raw/bdd100k \
        --output_root /data/processed/bdd100k \
        --splits      train val \
        --target_w    640 \
        --target_h    384 \
        --num_workers 8

Dependencies
------------
    pip install numpy opencv-python tqdm Pillow

BDD100K toolkit (optional, not required):
    https://github.com/bdd100k/bdd100k
"""



from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import argparse
import numpy as np
from tqdm import tqdm# Import Lib
import numpy as np
from pathlib import Path
import os
import cv2 as cv
import json
import ijson
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
import random
import logging
logging.basicConfig(
    filename="errors.log",
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

@dataclass
class Config:
    """Central configuration for the BDD100K conversion pipeline."""

    " Processed image resolution "
    TARGET_W : int = 640
    TARGET_H : int = 384
    MAX_WORKER : int = 8
    BATCH_SIZE : int = 5000
    " categories mapping and categories mapping to id"
    BDD_TO_UNIFIED: Dict[str, str] = field(default_factory= lambda : {
    "car":     "car",
    "truck":   "truck",
    "bus":     "truck",       # buses → truck
    "person":  "pedestrian",
    "rider":   "pedestrian",  # riders (on bike/motor) → pedestrian
    "bike": "bicycle",
    "motor":   "bicycle",     # motorcycles → bicycle
    "traffic light": "traffic_sign",
    "traffic sign": "traffic_sign",
    "train" : "truck"
    })

    CATEGORY_TO_ID: Dict[str, int] = field(default_factory= lambda : {
        "car":0,
        "truck":1,
        "pedestrian":2,
        "bicycle":3,     # motorcycles → bicycle
        "traffic_sign":4
    })

    # BDD100K original image size
    BDD_W = 1280
    BDD_H = 720

    # Image ID offset for BDD100K (nuScenes uses 100001–199999)
    IMAGE_ID_OFFSET = 100000

    # Minimum bounding box dimension in pixels (after resize) to keep
    MIN_BOX_PX = 4

class DataConverter:

    def __init__(self):
        self.config = Config()
        self.raw_path : Path = None
        self.json_path : Path = None
        self.processed_path : Path = None
        self.pjson_path : Path = None
        self.dataRecordIter : Path = None

    def verify_input(self, raw_path : str ,  json_path : str ,  processed_path : str, pjson_path : str):
        '''
        # Ensure prvided paths exists 
        # create json iterator
        
        '''
        self.raw_path = Path(raw_path)
        self.json_path = Path(json_path)
        if(not self.raw_path.exists() ) :
            raise Exception("Path is invalid")
        if(not self.json_path.exists()) :
            raise Exception(f"Json Path is invalid {str(self.json_path)}")
        self.processed_path = Path(processed_path)
        self.processed_path.mkdir(parents=True, exist_ok=True)
        self.pjson_path = Path(pjson_path)
        self.pjson_path.mkdir(parents=True, exist_ok=True)
        # print(" something path", self.processed_path)
        try: 
            self.annFile = open(json_path, 'r')
        except:
            raise ValueError("Error While opening Json file")
        
        self.dataRecordIter = ijson.items(self.annFile,'item')
        pass


    def get_image_name(self, record):
        if 'name' not in record :
            raise Exception("name is not present in record")
        return(record['name'])

    def process_labels(self, record, orig_h, orig_w):
        ''' return labels annotation in below format
        [{
            "id":          ann_id,
            "category_id": category,
            "bbox":        [x, y, xx, yy],
            "area":        round(bw * bh, 2),
            "iscrowd":     iscrowd
        },
        ]
        '''
        ann_rec = []
        scale_x = self.config.TARGET_W / orig_w
        scale_y = self.config.TARGET_H / orig_h
        for ann_id, label in enumerate(record.get("labels") or []):

            # Check for "ignore" attribute
            attrs    = label.get("attributes", {})
            ignored  = attrs.get("occluded") == "true" and attrs.get("truncated") == "true"
            # BDD100K also marks some boxes explicitly as ignored via a boolean
            # "ignore" key at the label level (present in some annotation versions)
            iscrowd  = 1 if ignored else 0

            # Bounding box — BDD100K uses {x1, y1, x2, y2} format
            box2d = label.get("box2d")
            if box2d is None:
                # print("box2d not there")
                continue

            x1 = float(box2d["x1"])
            y1 = float(box2d["y1"])
            x2 = float(box2d["x2"])
            y2 = float(box2d["y2"])

            # Clamp to original image bounds
            x1 = max(0.0, min(x1, orig_w))
            y1 = max(0.0, min(y1, orig_h))
            x2 = max(0.0, min(x2, orig_w))
            y2 = max(0.0, min(y2, orig_h))

            # Scale to target resolution
            x1  = round(x1 * scale_x, 2)
            y1  = round(y1 * scale_y, 2)
            x2  = round(x2 * scale_x, 2)
            y2  = round(y2 * scale_y, 2)

            # Drop tiny boxes after scaling

            if y2-y1 < self.config.MIN_BOX_PX or x2-x1 < self.config.MIN_BOX_PX:
                # print("size_small")
                continue

            # Final clamp at target resolution
            x1  = max(0.0, min(x1,  self.config.TARGET_W - 1))
            y1  = max(0.0, min(y1,  self.config.TARGET_H - 1))
            x2 = max(0.0, min(x2, self.config.TARGET_W - 1))
            y2 = max(0.0, min(y2, self.config.TARGET_H - 1))

            ann_rec.append({
                "id":          ann_id,
                "category_id": self.config.BDD_TO_UNIFIED[label['category']],
                "bbox":        [x1, y1, x2, y2],
                "area":        round((y2-y1) * (x2-x1), 2),
                "iscrowd":     iscrowd
            })
        return(ann_rec)
        

    def process(self, record, id):
        ''' 
        # process and individual entry (annotation and image)
        # save the process annotation and image processed folder
        '''
        img_name = self.get_image_name(record)
        image , (orig_h, orig_w) = self.process_image(img_name)
        anno_labels = self.process_labels(record, orig_h, orig_w)
        img_id = Path(img_name).stem
        anno = {
            "ann_id": id,
            "image_id": img_id,
            "labels": anno_labels
        }

        with open(Path(self.pjson_path) / str(str(id) + '.json'), 'w') as annFile:
            json.dump(anno, annFile)

        cv.imwrite(
            self.processed_path / str(str(id) +  '.jpg'),
            image,
            [cv.IMWRITE_JPEG_QUALITY, 95])
        pass


    def process_image(self, img_name) -> tuple[np.ndarray, tuple[int,int]]: 
        img_path : Path = self.raw_path / img_name
        if not img_path.is_file():
            raise Exception(f" image {str(img_path)} not found")
    
        image = cv.imread(img_path)
        orig_h, orig_w = image.shape[:2]
        image = cv.resize(image, (self.config.TARGET_W,self.config.TARGET_H), interpolation=cv.INTER_LINEAR)
        if image is None:
            raise Exception(f" image {str(img_path)} unable to read")
    
        return(image,(orig_h, orig_w))


        
        
    def _worker(self,args):
        ''' 
        # run process for each record
        '''
        record, img_id = args
        self.process(record, img_id)
        pass
    
    def execute(self, raw_path : str ,  json_path : str ,  processed_path : str , pjson_path : str):
        ''' 
        # run processing parallely by multithread process
        '''
        self.verify_input(raw_path ,  json_path ,  processed_path, pjson_path)
        pool = ThreadPoolExecutor(max_workers= self.config.MAX_WORKER)
        batchCnt = 0
        futures = {}
        for i, record in enumerate(self.dataRecordIter):
            
            future =  pool.submit(self._worker, (record, i+self.config.IMAGE_ID_OFFSET))
            futures[future] = (record, i+self.config.IMAGE_ID_OFFSET)
            if((i+1)%self.config.BATCH_SIZE == 0):
                batchCnt += 1
                for fut in tqdm(
                    as_completed(futures), total=len(futures),
                    desc="Processing ", unit="img"
                ):
                    task_arg = futures[fut]  
                    name = "unknown"
                    try:
                        name = task_arg[0]['name']
                        result = fut.result()
                    except Exception as e:
                        logging.error(f"Task failed for input: {name, task_arg[1]}\n, Error: {e}")

                futures.clear()
                print("batch Count = ", batchCnt)
        totalCnt = len(futures) + (self.config.BATCH_SIZE * batchCnt)
        for fut in tqdm(    
            as_completed(futures), total=len(futures),
            desc="Processing ", unit="img"
        ):
            task_arg = futures[fut]  
            name = "unknown"
            try:
                name = task_arg[0]['name']
                result = fut.result()
            except Exception as e:
                logging.error(f"Task failed for input: {name, task_arg[1]}\n, Error: {e}")

        print("\n\n\n__________________________________________\n\n\n ________________________________________")
        print(f"{totalCnt} files processed")






def main(args: argparse.Namespace) -> None:
    bdd_raw = str(args.bdd_raw)
    bdd_json = str(args.bdd_json)
    output_images  = str(args.output_images)
    output_json = str(args.output_json)

    dc = DataConverter()
    dc.execute(bdd_raw, bdd_json, output_images, output_json)


    print("\nDone. Next: run merge_datasets.py + validate_dataset.py .")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert BDD100K → unified COCO format with drivable-area masks."
    )
    parser.add_argument(
        "--bdd_raw", type=str, required=True,
        help=(
            "Path to BDD100K dataset :\n"
        ),
    )
    parser.add_argument(
        "--bdd_json", type=str, required=True,
        help=(
            "Path to json file :\n"
        ),
    )
    parser.add_argument(
        "--output_images", type=str, required= True,
        help="Output directory to store process images. ",
    )
    parser.add_argument(
        "--output_json", type=str, required= True,
        help="Output directory to store json file per image. ",
    )
    args = parser.parse_args()
    main(args)


'''
python scripts/convert_bdd100k.py --bdd_raw /home/omkalsait/MultiHeadObstacleDetection/data/raw/bdd100k/bdd100k/bdd100k/images/100k/val \
    --bdd_json /home/omkalsait/MultiHeadObstacleDetection/data/raw/bdd100k/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json \
    --output_images /home/omkalsait/MultiHeadObstacleDetection/data/processed/bdd100k/images/val \
    --output_json /home/omkalsait/MultiHeadObstacleDetection/data/processed/bdd100k/annotations/val
'''