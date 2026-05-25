import  torch
import torch.nn as nn
class uniform(nn.Module):
   def __init__(self,bits,symmetric:bool=False,channelwise:bool=False):
        super().__init__()
        self.n_bits=bits
        self.symmetric=symmetric
        self.channelwise=channelwise
        self.traning_mode=False


   def init_traing(self):
       self.traning_mode=True
   def end_traing(self):
       self.traning_mode=False
       
   def  forward(self,x):
            x_int=torch.round(x/self.scale)
            if self.symmetric==True:
              x_quant=x_int.clamp(-2**(self.n_bits-1),2**(self.n_bits-1)-1)
              x_dequant=x_quant*self.scale
            else :
              x_quant=(x_int+self.zero).clamp(0,2**(self.n_bits)-1)
              x_dequant=(x_quant+self.zero)*self.scale
            return x_dequant
   def __repr__(self):
        return f'{self.__class__.__name__}(n_bits={self.n_bits}, sym={self.symmetric}, channel_wise={self.channelwise})'

class twinuniform(uniform):
    def __init__(self, bits: int = 8, symmetric: bool = False, channelwise: bool = False):
        super().__init__(bits, symmetric, channelwise)
    def forward(self,x):
         x_pos=torch.round(x/self.scale[0]).clamp(0,2**(self.n_bits-1)-1)*self.scale[0]
         x_neg=torch.round(x/self.scale[1]).clamp(-2**(self.n_bits-1),0)*self.scale[1]
         x_dequant = (x_pos + x_neg).reshape_as(x)
         return x_dequant
     
