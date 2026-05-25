import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform


def accu(output,target):
    pre=output.argmax(dim=1)
    pre_value=output.max(dim=1)
    correct+=(pre==target).sum().item()
    return correct/target.size

    

root="D:/tiimm/timmvit/val"

transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor()])


model=timm.create_model('vit_base_patch16_224',pretrained=True)
cfg=resolve_data_config(model.default_cfg,model=model)
transforms=create_transform(**cfg)
dataset=ImageFolder(root,transform=transforms)
loader=DataLoader(dataset,batch_size=10,shuffle=True)
images,labels=next(iter(loader))
device="cuda:0"
model.to(device)
model.eval()
images=images.to(device)
labels=labels.to(device)
correct = 0
total = 0

with torch.no_grad():
    for i, (images, labels) in enumerate(loader):
        if i >= 10:  # 10个batch=100张
            break
        images = images.to(device)
        labels = labels.to(device)
        output = model(images)
        pred = output.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

acc = correct / total
print(acc)





print(images.shape)
print(labels.shape)
print(labels)
print(acc)
