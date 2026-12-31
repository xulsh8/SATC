import os
import cv2
import torch
import argparse
from torch.utils.data import DataLoader
from loadData import makeDataset, makeDatasetv2
from utils import Evaluator, get_logger
from tqdm import tqdm

from SATC import SegmentTargetChange
from configs import add_dataset_arguments, get_config


def main():
    parser = argparse.ArgumentParser(description='Change Detection Dataset Arguments')
    add_dataset_arguments(parser)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--list_path', '--data_list', required=True)
    parser.add_argument('--num_workers', type=int, default=0)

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
    evaluator = Evaluator(num_class=2)
    evaluator.reset()

    with open(args.list_path, "r") as f:
        data_list = [name.strip() for name in f if name.strip()]

    if args.data_name == "SECOND":
        dataset = makeDatasetv2(args.data_path, data_list, target_color=cfg["label_color"])
    else:
        dataset = makeDataset(args.data_path, data_list)
    dataloader = DataLoader(dataset, batch_size=1, num_workers=args.num_workers, drop_last=False, shuffle=False)

    output_dir = os.path.join("Visual_res", args.data_name)
    if args.data_name == "SECOND":
        output_dir = os.path.join(output_dir, args.type_name)
    mask_save_path = os.path.join(output_dir, "MaskRes")
    os.makedirs(mask_save_path, exist_ok=True)
    logger = get_logger(os.path.join(output_dir, "MetricRec.log"))

    for iter, data in enumerate(tqdm(dataloader)):
        img1, img2, gt, data_idx = data
        bs, h, w, _ = img1.shape
        _img1 = img1.squeeze(0).permute(2, 0, 1)
        _img2 = img2.squeeze(0).permute(2, 0, 1)
        label = gt.unsqueeze(1).numpy()

        diff_mask = model.predict(_img1, _img2)
        diff_mask = diff_mask.cpu().numpy().astype("uint8")

        cv2.imwrite(os.path.join(mask_save_path, f"{data_idx[0]}"), (diff_mask * 255).astype("uint8"))
        pred = diff_mask[None, None, :]
        evaluator.add_batch(label, pred)

    f1_score = evaluator.Pixel_F1_score()
    oa = evaluator.Pixel_Accuracy()
    rec = evaluator.Pixel_Recall_Rate()
    pre = evaluator.Pixel_Precision_Rate()
    iou = evaluator.Intersection_over_Union()
    kc = evaluator.Kappa_coefficient()

    logger.info(evaluator.confusion_matrix)
    logger.info(
        'Test\t test_Pre={:.4f}\t test_Rec:{:.4f}\t test_OA={:.4f}\t test_F1={:.4f}\t test_IoU={:.4f}\t test_KC={:.4f}'.format(
            pre, rec, oa, f1_score, iou, kc))


if __name__ == '__main__':
    main()



