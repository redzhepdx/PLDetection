import argparse

import pandas as pd
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from data import EfficientDetDataModule, DetectionDatasetAdaptor
from model import EfficientDetModel


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--data_path", type=str, help="Path of images.", required=True)
    arg("-t", "--annotation_path", type=str, help="Path of image annotations", required=True)
    return parser.parse_args()


def main():
    args = get_args()
    callback = ModelCheckpoint(
        dirpath="artifacts/",
        monitor="valid_loss",
        verbose=True,
        mode="min",
        save_top_k=-1
    )

    trainer = Trainer(
        gpus=[0],
        max_epochs=1,
        num_sanity_val_steps=1,
        callbacks=[callback],
        checkpoint_callback=True
    )

    df = pd.read_csv(args.annotation_path)
    num_classes = len(pd.unique(df["class"])) if "class" in df.columns else 1

    model = EfficientDetModel(
        num_classes=num_classes,
        img_size=512
    )

    model.train()

    train_data_path = args.data_path

    cars_train_ds = DetectionDatasetAdaptor(train_data_path, df)

    dm = EfficientDetDataModule(train_dataset_adaptor=cars_train_ds,
                                validation_dataset_adaptor=cars_train_ds,
                                num_workers=4,
                                batch_size=2)

    trainer.fit(model, dm)

    torch.save(model.state_dict(), 'trained_effdet')
    model.load_state_dict(torch.load('trained_effdet'))


if __name__ == '__main__':
    main()
