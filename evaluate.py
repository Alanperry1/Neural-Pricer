from __future__ import annotations 

import argparse 
import logging 
import sys 
from pathlib import Path 

import numpy as np 
import pandas as pd 
import torch 
from tqdm import tqdm 

from data .preprocess import FEATURE_COLS ,TARGET_COL ,load_split 
from models .baseline import crr_price 
from models .network import OptionsPricingNet 

logger =logging .getLogger (__name__ )

def _load_model (checkpoint :Path ,hidden_dim :int ,n_layers :int )->OptionsPricingNet :
    model =OptionsPricingNet .load (
    checkpoint ,
    n_features =len (FEATURE_COLS ),
    hidden_dim =hidden_dim ,
    n_layers =n_layers ,
    )
    model .eval ()
    return model 

def _nn_predict_batch (
model :OptionsPricingNet ,
df :pd .DataFrame ,
batch_size :int =2048 ,
)->np .ndarray :

    device =next (model .parameters ()).device 
    X =torch .tensor (df [FEATURE_COLS ].values ,dtype =torch .float32 )
    spots =df ["spot"].values .astype (np .float64 )

    preds_norm :list [np .ndarray ]=[]
    for start in range (0 ,len (X ),batch_size ):
        batch =X [start :start +batch_size ].to (device )
        with torch .no_grad ():
            out =model (batch ).cpu ().numpy ()
        preds_norm .append (out )

    price_norm =np .concatenate (preds_norm )
    return price_norm *spots 

def _crr_predict_row (row :pd .Series ,n_steps :int )->float :
    return crr_price (
    S =float (row ["spot"]),
    K =float (row ["strike"]),
    T =float (row ["T"]),
    r =float (row ["r"]),
    sigma =float (row ["sigma"]),
    option_type =str (row ["option_type"]),
    n_steps =n_steps ,
    )

def evaluate (
processed_path :Path ,
checkpoint :Path ,
output_path :Path ,
*,
hidden_dim :int =256 ,
n_layers :int =4 ,
crr_steps :int =200 ,
top_n :int =20 ,
)->pd .DataFrame :

    logger .info ("Loading test split from %s",processed_path )
    test_df =load_split (processed_path ,"test")
    logger .info ("Test rows: %d",len (test_df ))

    logger .info ("Running NN inference ...")
    model =_load_model (checkpoint ,hidden_dim ,n_layers )
    nn_prices =_nn_predict_batch (model ,test_df )

    logger .info (
    "Running CRR tree on %d rows (%d steps) ...",len (test_df ),crr_steps 
    )
    crr_prices =np .array (
    [
    _crr_predict_row (row ,crr_steps )
    for _ ,row in tqdm (test_df .iterrows (),total =len (test_df ))
    ]
    )

    results =test_df [
    [
    "contractSymbol","option_type","expiry","strike","spot",
    "bid","ask","mid_price","spread","T","sigma","r","fetch_date",
    ]
    ].copy ()

    results ["nn_price"]=nn_prices 
    results ["crr_price"]=crr_prices 
    results ["nn_mispricing"]=results ["nn_price"]-results ["mid_price"]
    results ["crr_mispricing"]=results ["crr_price"]-results ["mid_price"]
    results ["nn_abs_misprice"]=results ["nn_mispricing"].abs ()
    results ["actionable"]=results ["nn_abs_misprice"]>results ["spread"]

    nn_mae =results ["nn_mispricing"].abs ().mean ()
    crr_mae =results ["crr_mispricing"].abs ().mean ()
    nn_rmse =float (np .sqrt ((results ["nn_mispricing"]**2 ).mean ()))
    crr_rmse =float (np .sqrt ((results ["crr_mispricing"]**2 ).mean ()))
    n_actionable =int (results ["actionable"].sum ())

    logger .info ("="*60 )
    logger .info ("TEST SET RESULTS  (n=%d)",len (results ))
    logger .info ("%-28s  MAE=$%.4f   RMSE=$%.4f","Neural Network",nn_mae ,nn_rmse )
    logger .info ("%-28s  MAE=$%.4f   RMSE=$%.4f","CRR Binomial Tree",crr_mae ,crr_rmse )
    logger .info (
    "Actionable mispricings (|NN error| > spread): %d / %d  (%.1f%%)",
    n_actionable ,len (results ),100 *n_actionable /len (results ),
    )
    logger .info ("="*60 )

    ranked =results .sort_values ("nn_abs_misprice",ascending =False )
    output_path .parent .mkdir (parents =True ,exist_ok =True )
    ranked .to_csv (output_path ,index =False )
    logger .info ("Full results saved -> %s",output_path )

    print (f"\nTop {top_n } Mispricings by NN (test set)\n{'='*80 }")
    top =ranked .head (top_n )[
    [
    "contractSymbol","option_type","expiry","strike","spot",
    "bid","ask","mid_price","nn_price","nn_mispricing","actionable",
    ]
    ]
    with pd .option_context ("display.float_format","{:.4f}".format ,"display.max_columns",20 ):
        print (top .to_string (index =False ))
    print ()

    summary =pd .DataFrame (
    {
    "Model":["Neural Network","CRR Binomial Tree"],
    "MAE ($)":[nn_mae ,crr_mae ],
    "RMSE ($)":[nn_rmse ,crr_rmse ],
    }
    )
    print ("Summary\n"+summary .to_string (index =False ))
    print (
    f"\nActionable mispricings: {n_actionable }/{len (results )}  "
    f"({100 *n_actionable /len (results ):.1f}%)"
    )

    return results 

def _build_parser ()->argparse .ArgumentParser :
    p =argparse .ArgumentParser (description ="Evaluate NN vs CRR on test set.")
    p .add_argument ("--processed",default ="data/processed.parquet")
    p .add_argument ("--checkpoint",default ="checkpoints/model_best.pt")
    p .add_argument ("--output",default ="outputs/mispricings.csv")
    p .add_argument ("--hidden-dim",type =int ,default =256 )
    p .add_argument ("--n-layers",type =int ,default =4 )
    p .add_argument ("--crr-steps",type =int ,default =200 )
    p .add_argument ("--top-n",type =int ,default =20 )
    p .add_argument ("--verbose",action ="store_true")
    return p 

def main (argv :list [str ]|None =None )->None :
    args =_build_parser ().parse_args (argv )
    logging .basicConfig (
    level =logging .DEBUG if args .verbose else logging .INFO ,
    format ="%(asctime)s %(levelname)s %(message)s",
    stream =sys .stdout ,
    )
    evaluate (
    processed_path =Path (args .processed ),
    checkpoint =Path (args .checkpoint ),
    output_path =Path (args .output ),
    hidden_dim =args .hidden_dim ,
    n_layers =args .n_layers ,
    crr_steps =args .crr_steps ,
    top_n =args .top_n ,
    )

if __name__ =="__main__":
    main ()
