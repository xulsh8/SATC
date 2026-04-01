import torch
import argparse
import cv2

from SATC import SegmentTargetChange
from configs.building_dataset_config import BUILDING_DATASET_CONFIGS
from configs.second_config import SECOND_DATASET_CONFIGS

def get_config(data_name, type_name):
    if data_name in BUILDING_DATASET_CONFIGS:
        return BUILDING_DATASET_CONFIGS[data_name]
    elif data_name == "SECOND":
        if type_name not in SECOND_DATASET_CONFIGS:
            raise ValueError(f"Unknown type: {type_name}")
        return SECOND_DATASET_CONFIGS[type_name]
    else:
        raise ValueError(f"Unknown dataset: {data_name}")

def main():
    parser = argparse.ArgumentParser(description='Change Detection Dataset Arguments')
    # Add arguments
    parser.add_argument('--data_name', type=str, default=None,
                        choices=["LEVIR-CD", "WHU-CD", "BANDON", "S2Looking", "SECOND"])
    parser.add_argument('--type_name', type=str, default=None,
                        choices=["building", "tree", "water", "Low vegetation", "surface", "playground"])
    parser.add_argument('--img1_path', type=str, default=None)
    parser.add_argument('--img2_path', type=str, default=None)

    args = parser.parse_args()
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Current Device is {device}.")

    cfg = get_config(args.data_name, args.type_name)

    bpe_path = "./assets/bpe_simple_vocab_16e6.txt.gz"
    checkpoint_path = "sam3/checkpoint/sam3.pt"

    model = SegmentTargetChange(cfg["target_prompts"],
                                cfg["background_prompts"],
                                confidence_threshold=cfg["confidence_threshold"],
                                change_threshold=cfg["change_threshold"],
                                area_threshold=cfg["area_threshold"],
                                bpe_path=bpe_path,
                                checkpoint_path=checkpoint_path)

    img1 = cv2.imread(args.img1_path)
    _img1 = img1[:, :, ::-1].copy()
    _img1 = torch.as_tensor(_img1).permute(2, 0, 1)

    img2 = cv2.imread(args.img2_path)
    _img2 = img2[:, :, ::-1].copy()
    _img2 = torch.as_tensor(_img2).permute(2, 0, 1)

    diff_mask = model.predict(_img1, _img2)
    diff_mask = diff_mask.cpu().numpy().astype("uint8")
    cv2.imwrite( "./demo_result.png", diff_mask * 255)

if __name__ == '__main__':
    main()



