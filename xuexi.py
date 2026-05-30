import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class SimpleQuantizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.zero_point = nn.Parameter(torch.tensor(3.0))
        self.inited = False

    def forward(self, x):
        if not self.inited:
            raise RuntimeError("quantizer not inited")
        q = torch.round(x / self.scale + self.zero_point)
        return (q - self.zero_point) * self.scale

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 5)
        self.quant = SimpleQuantizer()

    def forward(self, x):
        x = self.fc(x)
        return self.quant(x)

def make_data(num_samples=1000):
    x = torch.randn(num_samples, 10)
    y = torch.randint(0, 5, (num_samples,))
    return DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)

def main():
    train_loader = make_data(1000)

    model = SimpleModel()
    model.quant.inited = True

    # 只做一次前向，目的是让模型有参数并保存
    for x, _ in train_loader:
        out = model(x)
        break

    save_path = "simple_quant_checkpoint.pth"
    torch.save(model.state_dict(), save_path)

    print("Saved state_dict keys:")
    for k in model.state_dict().keys():
        print(" ", k)

    ckpt = torch.load(save_path)
    print("\nLoaded checkpoint keys:")
    for k in ckpt.keys():
        print(" ", k)

    # 新模型，默认 scale/zero_point 不一样
    new_model = SimpleModel()
    print("\nBefore load:")
    print(" new_model.quant.scale =", new_model.quant.scale.item())
    print(" new_model.quant.zero_point =", new_model.quant.zero_point.item())

    result = new_model.load_state_dict(ckpt, strict=False)
    print("\nload_state_dict result:", result)

    print("\nAfter load:")
    print(" new_model.quant.scale =", new_model.quant.scale.item())
    print(" new_model.quant.zero_point =", new_model.quant.zero_point.item())

    # 如果想看 checkpoint 里具体 tensor
    print("\nCheckpoint tensor sample:")
    print(" ckpt['quant.scale'] =", ckpt["quant.scale"])
    print(" ckpt['quant.zero_point'] =", ckpt["quant.zero_point"])

if __name__ == "__main__":
    main()