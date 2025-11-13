from pathlib import Path

import pandas as pd
import torch

from data import EfficientDetDataModule, DetectionDatasetAdaptor
from model import EfficientDetModel
from tools import show_image


def main():
    dataset_path = Path('/home/redzhep/workspace_redzhep/pro_projects/PLDetectionPipeline/archive/data')
    train_data_path = dataset_path / 'training_images'

    df = pd.read_csv(dataset_path / 'train_solution_bounding_boxes.csv')

    model = EfficientDetModel(
        num_classes=1,
        img_size=512
    )

    model.load_state_dict(torch.load('trained_effdet'))
    model.switch_eval_mode()

    cars_train_ds = DetectionDatasetAdaptor(train_data_path, df)

    dm = EfficientDetDataModule(train_dataset_adaptor=cars_train_ds,
                                validation_dataset_adaptor=cars_train_ds,
                                num_workers=4,
                                batch_size=2)

    loader = dm.val_dataloader()
    dl_iter = iter(loader)
    batch = next(dl_iter)

    images, annotations, targets, image_ids = batch

    predicted_bboxes, predicted_class_labels, predicted_class_confidences = model.predict(images)
    print(predicted_bboxes)
    image, _, _, _ = cars_train_ds.get_image_and_labels_by_idx(0)
    show_image(image.resize((512, 512)), predicted_bboxes[0])


if __name__ == '__main__':
    main()
