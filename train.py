from __future__ import annotations 

import argparse 
import csv 
import logging 
import sys 
from pathlib import Path 

import numpy as np 
import pandas as pd 
import torch 
import torch .nn as nn 
from torch .utils .data import DataLoader 

from data .preprocess import FEATURE_COLS ,TARGET_COL ,load_split 
from models .network import OptionsDataset ,OptionsPricingNet 

logger =logging .getLogger (__name__ )

def df_to_tensors (
df :pd .DataFrame ,
device :torch .device ,
)->tuple [torch .Tensor ,torch .Tensor ]:
    X =torch .tensor (df [FEATURE_COLS ].values ,dtype =torch .float32 ,device =device )
    y =torch .tensor (df [TARGET_COL ].values ,dtype =torch .float32 ,device =device )
    return X ,y 

def rmse (pred :torch .Tensor ,target :torch .Tensor )->float :
    return float (torch .sqrt (torch .mean ((pred -target )**2 )).item ())

def train (
processed_path :Path ,
checkpoint_dir :Path ,
log_path :Path ,
*,
epochs :int =200 ,
batch_size :int =512 ,
lr :float =1e-3 ,
hidden_dim :int =256 ,
n_layers :int =4 ,
dropout :float =0.1 ,
patience :int =20 ,
device_str :str ="auto",
)->OptionsPricingNet :

    if device_str =="auto":
        device =torch .device ("cuda"if torch .cuda .is_available ()else "cpu")
    else :
        device =torch .device (device_str )
    logger .info ("Training on device: %s",device )

    train_df =load_split (processed_path ,"train")
    val_df =load_split (processed_path ,"val")
    logger .info ("Train: %d rows  Val: %d rows",len (train_df ),len (val_df ))

    X_train ,y_train =df_to_tensors (train_df ,device )
    X_val ,y_val =df_to_tensors (val_df ,device )

    model =OptionsPricingNet (
    n_features =len (FEATURE_COLS ),
    hidden_dim =hidden_dim ,
    n_layers =n_layers ,
    dropout =dropout ,
    ).to (device )

    model .normalizer .fit (X_train )
    logger .info ("Feature means: %s",model .normalizer .mean .tolist ())
    logger .info ("Feature stds:  %s",model .normalizer .std .tolist ())

    ds_train =OptionsDataset (X_train ,y_train )
    loader =DataLoader (ds_train ,batch_size =batch_size ,shuffle =True )

    optimiser =torch .optim .Adam (model .parameters (),lr =lr )
    scheduler =torch .optim .lr_scheduler .CosineAnnealingLR (
    optimiser ,T_max =epochs ,eta_min =lr /100 
    )
    criterion =nn .MSELoss ()

    checkpoint_dir .mkdir (parents =True ,exist_ok =True )
    log_path .parent .mkdir (parents =True ,exist_ok =True )
    best_val_loss =float ("inf")
    epochs_no_improve =0 
    best_epoch =0 

    log_rows :list [dict ]=[]
    best_ckpt =checkpoint_dir /"model_best.pt"

    logger .info ("Starting training for up to %d epochs (patience=%d)",epochs ,patience )

    for epoch in range (1 ,epochs +1 ):

        model .train ()
        train_losses :list [float ]=[]

        for X_batch ,y_batch in loader :
            optimiser .zero_grad ()
            pred =model (X_batch )
            loss =criterion (pred ,y_batch )
            loss .backward ()
            nn .utils .clip_grad_norm_ (model .parameters (),max_norm =1.0 )
            optimiser .step ()
            train_losses .append (loss .item ())

        scheduler .step ()
        train_loss =float (np .mean (train_losses ))

        model .eval ()
        with torch .no_grad ():
            val_pred =model (X_val )
            val_loss =criterion (val_pred ,y_val ).item ()
            val_rmse =rmse (val_pred ,y_val )

        log_rows .append (
        {
        "epoch":epoch ,
        "train_loss":train_loss ,
        "val_loss":val_loss ,
        "val_rmse":val_rmse ,
        "lr":scheduler .get_last_lr ()[0 ],
        }
        )

        if epoch %10 ==0 or epoch ==1 :
            logger .info (
            "Epoch %4d/%d  train=%.6f  val=%.6f  rmse=%.4f  lr=%.2e",
            epoch ,
            epochs ,
            train_loss ,
            val_loss ,
            val_rmse ,
            scheduler .get_last_lr ()[0 ],
            )

        if val_loss <best_val_loss -1e-8 :
            best_val_loss =val_loss 
            best_epoch =epoch 
            epochs_no_improve =0 
            model .save (best_ckpt )
        else :
            epochs_no_improve +=1 
            if epochs_no_improve >=patience :
                logger .info (
                "Early stopping at epoch %d  (best val_loss=%.6f at epoch %d)",
                epoch ,
                best_val_loss ,
                best_epoch ,
                )
                break 

    with open (log_path ,"w",newline ="")as f :
        writer =csv .DictWriter (f ,fieldnames =["epoch","train_loss","val_loss","val_rmse","lr"])
        writer .writeheader ()
        writer .writerows (log_rows )
    logger .info ("Training log -> %s",log_path )
    logger .info (
    "Best model -> %s  (epoch %d, val_loss=%.6f)",
    best_ckpt ,
    best_epoch ,
    best_val_loss ,
    )

    model =OptionsPricingNet .load (
    best_ckpt ,
    device =device ,
    n_features =len (FEATURE_COLS ),
    hidden_dim =hidden_dim ,
    n_layers =n_layers ,
    dropout =dropout ,
    )
    return model 

def _build_parser ()->argparse .ArgumentParser :
    p =argparse .ArgumentParser (description ="Train the options pricing MLP.")
    p .add_argument ("--processed",default ="data/processed.parquet")
    p .add_argument ("--checkpoint-dir",default ="checkpoints")
    p .add_argument ("--log",default ="outputs/training_log.csv")
    p .add_argument ("--epochs",type =int ,default =200 )
    p .add_argument ("--batch-size",type =int ,default =512 )
    p .add_argument ("--lr",type =float ,default =1e-3 )
    p .add_argument ("--hidden-dim",type =int ,default =256 )
    p .add_argument ("--n-layers",type =int ,default =4 )
    p .add_argument ("--dropout",type =float ,default =0.1 )
    p .add_argument ("--patience",type =int ,default =20 )
    p .add_argument ("--device",default ="auto",help ="'auto', 'cpu', or 'cuda'")
    p .add_argument ("--verbose",action ="store_true")
    return p 

def main (argv :list [str ]|None =None )->None :
    args =_build_parser ().parse_args (argv )
    logging .basicConfig (
    level =logging .DEBUG if args .verbose else logging .INFO ,
    format ="%(asctime)s %(levelname)s %(message)s",
    stream =sys .stdout ,
    )
    train (
    processed_path =Path (args .processed ),
    checkpoint_dir =Path (args .checkpoint_dir ),
    log_path =Path (args .log ),
    epochs =args .epochs ,
    batch_size =args .batch_size ,
    lr =args .lr ,
    hidden_dim =args .hidden_dim ,
    n_layers =args .n_layers ,
    dropout =args .dropout ,
    patience =args .patience ,
    device_str =args .device ,
    )

if __name__ =="__main__":
    main ()
