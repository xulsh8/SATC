import torch
import argparse
import cv2

from SATC import SegmentTargetChange
from configs import add_dataset_arguments, get_config


def main():
    parser = argparse.ArgumentParser(description='Change Detection Dataset Arguments')
    add_dataset_arguments(parser)
    parser.add_argument('--img1_path', type=str, required=True)
    parser.add_argument('--img2_path', type=str, required=True)

    args = parser.parse_args()
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Current Device is {device}.")

    try:
        cfg = get_config(args.data_name, args.type_name)
    except ValueError as exc:
        parser.error(str(exc))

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



