import cv2 as cv
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse
import random
import numpy as np

class Printer:
    def __init__(self, image_folder, row = 3, col = 3 , anno_folder = None ):
        self.image_folder = Path(image_folder)
        if(not self.image_folder.exists() ) :
            raise Exception(f"Image folder Path is invalid {str(self.image_folder)}")
        
        self.anno_folder = anno_folder
        self.annoFlag = False
        if anno_folder is not None and anno_folder != '':
            self.anno_folder = Path(anno_folder)      
            if(self.anno_folder.exists()) :
                self.annoFlag = True
            else:
                print(f"Annotation path not found {str(self.anno_folder)}")

        self.row = row
        self.col = col


    def run(self):
        """
        annotations: list of dicts like:
            {
                "bbox": [x1, y1, x2, y2],
                "category_id": int,
                "iscrowd": 0 or 1
            }
        class_names: list or dict mapping category_id -> name
        """
        folder = Path("your/folder/path")

        files = [f for f in self.image_folder.iterdir()
                if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        print(self.col*4,self.row*3, self.row, self.col)
        fig = plt.figure(figsize=(10,7))
        i = 0
        retry = 0
        while i < self.row * self.col and retry < 10:

            img_name = random.choice(files)
            image = cv.imread(self.image_folder / img_name)
            if image is None:
                retry += 1
                print(f'image is None {image_name}')
                continue

            if self.annoFlag : 
                anno_path = ''
                
                try:     
                    anno_path = self.anno_folder / str(str(Path(img_name).stem)+'.json')
                    f =  open(anno_path,'r')
                    anno = json.load(f)
                except:
                    retry += 1
                    print(f'unable to load annotation {anno_path}')
                    continue

                labels = anno.get('labels')
                for label in labels:
                    x1, y1, lx, ly = map(int, label["bbox"])
                    cat_id = label["category_id"]
                    iscrowd = label.get("iscrowd", 0)
                    # Color: red if crowded, green otherwise
                    color = (0, 0, 255) if iscrowd else (0, 255, 0)

                    # Draw bounding box
                    # cv.rectangle(image, (x1-lx>>1, y1-ly>>1), (x1+lx>>1, y1+ly>>1), color, 2)
                    cv.rectangle(image, (x1,y1),(lx,ly), color, 2)

                    # # Draw label background
                    # (text_w, text_h), _ = cv.getTextSize(cat_id, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    # cv.rectangle(image, (x1, y1 - text_h - 5), (x1 + text_w, y1), color, -1)

                    # Put text
                    cv.putText(image,cat_id,(x1, y1 - 3),cv.FONT_HERSHEY_SIMPLEX,0.5,(255, 255, 255),1,cv.LINE_AA)

            ax = fig.add_subplot(self.row, self.col, i+1)
            ax.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
            plt.axis('off')
            i+=1
        fig.tight_layout()
        fig.canvas.draw()
        # Convert to numpy array
        print(" height and width " , fig.canvas.get_width_height())
        img_np = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
        print(f"img_np shape {img_np.shape}")
        img_np = img_np.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        img_np = img_np[:, :, 1:4]
        # Convert RGB → BGR (for OpenCV)
        img_np = cv.cvtColor(img_np, cv.COLOR_RGB2BGR)

        # --- Show using OpenCV ---
        cv.imshow("Grid", img_np)
        while True:
            if cv.waitKey(1) & 0xFF == ord('q'):
                break

        cv.destroyAllWindows()





def main(args: argparse.Namespace) -> None:
    img = str(args.img)
    row = int(args.row)
    col  = int(args.col)
    anno = str(args.anno)

    pr = Printer(img, row, col, anno)
    pr.run()



# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="display images with annotation"
    )
    parser.add_argument(
        "--img", type=str, required=True,
        help=(
            "Path to image Folder :\n"
        ),
    )
    parser.add_argument(
        "--row", type=int, default = 3,
        help=(
            "number of rows :\n"
        ),
    )
    parser.add_argument(
        "--col", type=int, default = 3,
        help=(
            "number of cols :\n"
        ),
    )
    parser.add_argument(
        "--anno", type=str, default = '',
        help="Path to annotation folder. ",
    )
    args = parser.parse_args()
    main(args)


'''
python scripts/display_image.py --img /home/omkalsait/MultiHeadObstacleDetection/data/processed/bdd100k/images/val \
    --row 3 --col 3 --anno /home/omkalsait/MultiHeadObstacleDetection/data/processed/bdd100k/annotations/val
'''
