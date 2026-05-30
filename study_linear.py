from quant_layers.study_uniform import *
import torch
import torch.nn as nn
import torch.nn.functional as F

class minmaxlinear(nn.Linear):
    def __init__(self,in_features,out_features,a_bit,w_bit,mode,bias:bool=False):
        super().__init__(in_features, out_features, bias)
        self.mode=mode
        self.a_bit=a_bit
        self.w_bit=w_bit
        self.a_quant=uniform(a_bit,symmetric=True,channelwise=False)
        self.w_quant=uniform(w_bit,symmetric=True,channelwise=False)
    
   

    def forward(self,x):
        if self.mode=='raw':
          result=F.linear(x,self.weight,self.bias)
        if self.mode=='quant':
          result=self.quant_forward(x)
        return result
        


    def quant_forward(self,x):
        self.bias=None
        x_q=self.a_quant(x)
        w_q=self.w_quant(self.weight)
        result=F.linear(x_q,w_q,self.bias)
        return result
    

class channelwiselinear(minmaxlinear):
   def __init__(self,in_features,out_features,a_bit,w_bit,mode,bias:bool=False):
      super().__init__(in_features, out_features, bias,mode)
      self.a_quant=uniform(a_bit,symmetric=True,channelwise=True)
      self.w_quant=uniform(w_bit,symmetric=True,channelwise=True)


   def search_a_scale(self):
      initial_a_scale=self.raw_input.
      
      
