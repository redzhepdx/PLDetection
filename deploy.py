import torch
import torch.onnx
from effdet import get_efficientdet_config, EfficientDet, DetBenchPredict

from model import DetectionMode, EfficientDetModel


def custom_convert():
    config = get_efficientdet_config('efficientdet_d3')
    net = EfficientDet(config, pretrained_backbone=True)
    net = DetBenchPredict(net)
    net.eval()
    model = net.model
    model.eval()
    torch.onnx.export(model.cuda(),  # model being run
                      torch.randn(1, 3, 512, 512).cuda(),  # model input (or a tuple for multiple inputs)
                      "effdet_modelpart.onnx",  # where to save the model (can be a file or file-like object)
                      input_names=['input'],  # the model's input names
                      output_names=['output'],
                      opset_version=13, verbose=True)  # the model's output names


def main():
    model = EfficientDetModel(
        num_classes=1,
        img_size=512,
        mode=DetectionMode.EVAL
    ).cuda()

    model.load_state_dict(torch.load('trained_effdet'))
    model.switch_eval_mode()
    model.model.model.toggle_head_bn_level_first()

    dummy_input = torch.rand(1, 3, 512, 512).float().cuda()

    # traced_effdet_model = torch.jit.trace(model, dummy_input)
    # traced_effdet_model.save("deploy_efficiendet.pth")

    torch.onnx.export(model.model,
                      dummy_input,
                      "efficientdet.onnx",
                      opset_version=13,
                      input_names=["input"],
                      output_names=["output"],
                      verbose=True
                      )


if __name__ == '__main__':
    main()
