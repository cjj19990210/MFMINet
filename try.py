from nets.deeplabv3_plus import DeepLab
from nets.resnet import resnet50, resnet101
from utils import EvalCallback

input_shape         = [256, 256]
num_classes =6
VOCdevkit_path  = '../dataset/vaihingen256/VOCdevkit'
save_dir            = 'logs'
log_dir         = os.path.join(save_dir, "loss_" + str(time_str))

with open(os.path.join(VOCdevkit_path, "VOC2012/ImageSets/Segmentation/val.txt"), "r") as f:
    val_lines = f.readlines()
model   = DeepLab(num_classes=6, backbone='Resnet', downsample_factor=16, pretrained=True)
eval_callback = EvalCallback((model, input_shape, num_classes, val_lines, VOCdevkit_path, log_dir, True, \
                                            eval_flag=True, period=1))

epoch_end = eval_callback.on_epoch_end()