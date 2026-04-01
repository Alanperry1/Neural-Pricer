from __future__ import annotations 

from pathlib import Path 

import torch 
import torch .nn as nn 

class FeatureNormalizer (nn .Module ):

    def __init__ (self ,n_features :int =5 )->None :
        super ().__init__ ()
        self .register_buffer ("mean",torch .zeros (n_features ))
        self .register_buffer ("std",torch .ones (n_features ))
        self ._fitted =False 

    def fit (self ,X :torch .Tensor )->None :

        self .mean .copy_ (X .mean (dim =0 ))
        self .std .copy_ (X .std (dim =0 ).clamp (min =1e-8 ))
        self ._fitted =True 

    def forward (self ,X :torch .Tensor )->torch .Tensor :
        return (X -self .mean )/self .std 

class OptionsPricingNet (nn .Module ):

    def __init__ (
    self ,
    n_features :int =5 ,
    hidden_dim :int =256 ,
    n_layers :int =4 ,
    dropout :float =0.1 ,
    )->None :
        super ().__init__ ()
        self .normalizer =FeatureNormalizer (n_features )

        layers :list [nn .Module ]=[]
        in_dim =n_features 
        for _ in range (n_layers ):
            layers +=[
            nn .Linear (in_dim ,hidden_dim ),
            nn .BatchNorm1d (hidden_dim ),
            nn .ReLU (),
            nn .Dropout (dropout ),
            ]
            in_dim =hidden_dim 

        layers .append (nn .Linear (hidden_dim ,1 ))
        self .net =nn .Sequential (*layers )

    def forward (self ,X :torch .Tensor )->torch .Tensor :

        X_norm =self .normalizer (X )
        out =self .net (X_norm ).squeeze (-1 )
        return torch .clamp (out ,min =0.0 )

    def save (self ,path :Path |str )->None :
        path =Path (path )
        path .parent .mkdir (parents =True ,exist_ok =True )
        torch .save (self .state_dict (),path )

    @classmethod 
    def load (
    cls ,
    path :Path |str ,
    device :torch .device |str ="cpu",
    **kwargs ,
    )->"OptionsPricingNet":
        model =cls (**kwargs )
        state =torch .load (path ,map_location =device ,weights_only =True )
        model .load_state_dict (state )
        model .eval ()
        return model 

class OptionsDataset (torch .utils .data .Dataset ):

    def __init__ (self ,X :torch .Tensor ,y :torch .Tensor )->None :
        assert len (X )==len (y ),"X and y must have the same number of rows"
        self .X =X 
        self .y =y 

    def __len__ (self )->int :
        return len (self .X )

    def __getitem__ (self ,idx :int )->tuple [torch .Tensor ,torch .Tensor ]:
        return self .X [idx ],self .y [idx ]
