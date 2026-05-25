import torch
from quant_layers.study_uniform import uniform, twinuniform

x = torch.tensor([-1.2, -0.3, 0.0, 0.7, 1.4])

# 对称量化：只需要 scale
q = uniform(bits=8, symmetric=True)
q.scale = (1.4)/127
y = q(x)
print(y)

# 非对称量化：需要 scale + zero
q2 = uniform(bits=8, symmetric=False)
q2.scale = (1.4+1.2)/255
q2.zero = round(-128-(-1.2)/q2.scale)
y2 = q2(x)
print(y2)

# twin：scale 需要 2 个值（正/负）
qt = twinuniform(bits=8)
qt.scale = torch.tensor([1,-2])
y3 = qt(x)
print(y3)