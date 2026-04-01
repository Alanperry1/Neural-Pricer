from __future__ import annotations 

import argparse 
import logging 
import math 
import sys 
from dataclasses import dataclass 
from pathlib import Path 

import torch 

from data .preprocess import FEATURE_COLS 
from models .network import OptionsPricingNet 

logger =logging .getLogger (__name__ )

_IDX_MONEYNESS =FEATURE_COLS .index ("moneyness")
_IDX_T =FEATURE_COLS .index ("T")
_IDX_SIGMA =FEATURE_COLS .index ("sigma")
_IDX_R =FEATURE_COLS .index ("r")
_IDX_OPT_TYPE =FEATURE_COLS .index ("option_type_num")

@dataclass 
class Greeks :
    delta :float 
    gamma :float 
    vega :float 
    theta :float 

    model_price :float 
    spot :float 

    def __str__ (self )->str :
        return (
        f"Model price : ${self .model_price :.4f}\n"
        f"Delta       : {self .delta :+.6f}\n"
        f"Gamma       : {self .gamma :+.6f}\n"
        f"Vega        : {self .vega :+.6f}  (per 1% sigma move)\n"
        f"Theta       : {self .theta :+.6f}  ($ / calendar day)"
        )

def compute_greeks (
model :OptionsPricingNet ,
S :float ,
K :float ,
T :float ,
r :float ,
sigma :float ,
option_type :str ,
eps_frac :float =0.01 ,
)->Greeks :

    model .eval ()
    device =next (model .parameters ()).device 

    eps_S =max (S *eps_frac ,0.01 )
    eps_sigma =max (sigma *eps_frac ,1e-4 )
    eps_T =max (T *eps_frac ,1e-4 )

    opt_type_num =0.0 if option_type =="call"else 1.0 

    def price (S_ :float =S ,sigma_ :float =sigma ,T_ :float =T )->float :
        moneyness_ =math .log (S_ /K )
        x =torch .tensor (
        [[moneyness_ ,T_ ,sigma_ ,r ,opt_type_num ]],
        dtype =torch .float32 ,
        device =device ,
        )
        with torch .no_grad ():
            return model (x ).item ()*S_ 

    P0 =price ()

    P_S_up =price (S_ =S +eps_S )
    P_S_down =price (S_ =S -eps_S )
    delta =(P_S_up -P_S_down )/(2.0 *eps_S )

    gamma =(P_S_up -2.0 *P0 +P_S_down )/(eps_S **2 )

    P_sig_up =price (sigma_ =sigma +eps_sigma )
    P_sig_down =price (sigma_ =sigma -eps_sigma )
    vega_per_unit =(P_sig_up -P_sig_down )/(2.0 *eps_sigma )

    vega =vega_per_unit *0.01 

    P_T_up =price (T_ =T +eps_T )
    P_T_down =price (T_ =T -eps_T )
    theta_per_year =-(P_T_up -P_T_down )/(2.0 *eps_T )
    theta =theta_per_year /365.0 

    return Greeks (
    delta =delta ,
    gamma =gamma ,
    vega =vega ,
    theta =theta ,
    model_price =P0 ,
    spot =S ,
    )

def _build_parser ()->argparse .ArgumentParser :
    p =argparse .ArgumentParser (
    description ="Compute numerical Greeks from the trained NN model."
    )
    p .add_argument ("--checkpoint",default ="checkpoints/model_best.pt")
    p .add_argument ("--hidden-dim",type =int ,default =256 )
    p .add_argument ("--n-layers",type =int ,default =4 )
    p .add_argument ("--S",type =float ,required =True ,help ="Spot price")
    p .add_argument ("--K",type =float ,required =True ,help ="Strike price")
    p .add_argument ("--T",type =float ,required =True ,help ="Time to expiry (years)")
    p .add_argument ("--sigma",type =float ,required =True ,help ="Implied vol (e.g. 0.20)")
    p .add_argument ("--r",type =float ,default =0.05 ,help ="Risk-free rate (e.g. 0.05)")
    p .add_argument ("--type",dest ="option_type",default ="call",choices =["call","put"])
    p .add_argument ("--verbose",action ="store_true")
    return p 

def main (argv :list [str ]|None =None )->None :
    args =_build_parser ().parse_args (argv )
    logging .basicConfig (
    level =logging .DEBUG if args .verbose else logging .INFO ,
    format ="%(levelname)s %(message)s",
    stream =sys .stdout ,
    )

    model =OptionsPricingNet .load (
    args .checkpoint ,
    n_features =len (FEATURE_COLS ),
    hidden_dim =args .hidden_dim ,
    n_layers =args .n_layers ,
    )

    g =compute_greeks (
    model =model ,
    S =args .S ,
    K =args .K ,
    T =args .T ,
    r =args .r ,
    sigma =args .sigma ,
    option_type =args .option_type ,
    )
    print (f"\nGreeks for {args .option_type .upper ()}  S={args .S }  K={args .K }  "
    f"T={args .T }y  sigma={args .sigma }  r={args .r }\n")
    print (g )

if __name__ =="__main__":
    main ()
