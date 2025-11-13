import argparse
import json

import pandas as pd
import pytorch_lightning as pl
import torch
from tqdm import tqdm

from data import EfficientDetDataModule, DetectionDatasetAdaptor, DetectionDatasetAdaptorInference
from model import EfficientDetModel, DetectionMode


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--data_path", type=str, help="Path of images.", required=True)
    arg("-t", "--annotation_path", type=str, help="Path of image annotations", required=False,
        default="default")
    arg("-i", "--infer", action='store_true', help="Just inference")
    return parser.parse_args()


def main():
    args = get_args()

    dataset_path = args.data_path

    if args.infer:
        model = EfficientDetModel(
            num_classes=1,
            img_size=512,
            mode=DetectionMode.EVAL
        )

        model.load_state_dict(torch.load('trained_effdet'))
        model.switch_eval_mode()

        results = {}

        dataset_adaptor = DetectionDatasetAdaptorInference(dataset_path)

        for idx in tqdm(range(len(dataset_adaptor))):
            image, index, image_name = dataset_adaptor.get_image_and_labels_by_idx(idx)
            predicted_bboxes, predicted_class_labels, predicted_class_confidences = model.predict(image)
            results[image_name] = {
                "bbox": predicted_bboxes,
                "class": predicted_class_labels
            }

        with open("prediction_outputs.json", "w") as fp:
            json.dump(results, fp)


    else:
        model = EfficientDetModel(
            num_classes=1,
            img_size=512,
            mode=DetectionMode.TRAIN
        )

        model.load_state_dict(torch.load('trained_effdet'))
        model.switch_eval_mode()

        annotations = args.annotation_path

        df = pd.read_csv(annotations)

        dataset_adaptor = DetectionDatasetAdaptor(dataset_path, df)

        dm = EfficientDetDataModule(train_dataset_adaptor=dataset_adaptor,
                                    validation_dataset_adaptor=dataset_adaptor,
                                    num_workers=4,
                                    batch_size=1)

        trainer = pl.Trainer(
            gpus=1
        )

        trainer.test(model, dataloaders=dm.val_dataloader())


if __name__ == '__main__':
    main()
