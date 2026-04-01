from __future__ import annotations 

import argparse 
import logging 
import sys 
from pathlib import Path 

import numpy as np 
import pandas as pd 

logger =logging .getLogger (__name__ )

MONEYNESS_BOUNDS =(-1.5 ,1.5 )
MIN_T_DAYS =7 
MAX_SPREAD_FRAC =0.50 
FEATURE_COLS =["moneyness","T","sigma","r","option_type_num"]
TARGET_COL ="price_norm"

def build_features (df :pd .DataFrame )->pd .DataFrame :

    out =df .copy ()

    out ["mid_price"]=(out ["bid"]+out ["ask"])/2.0 
    out ["spread"]=out ["ask"]-out ["bid"]

    out ["expiry_dt"]=pd .to_datetime (out ["expiry"])
    out ["fetch_dt"]=pd .to_datetime (out ["fetch_date"])
    out ["days_to_expiry"]=(out ["expiry_dt"]-out ["fetch_dt"]).dt .days 
    out ["T"]=out ["days_to_expiry"]/365.0 

    out ["moneyness"]=np .log (out ["spot"]/out ["strike"])

    out ["sigma"]=out ["impliedVolatility"]

    out ["r"]=out ["risk_free_rate"]

    out ["option_type_num"]=(out ["option_type"]=="put").astype (float )

    out [TARGET_COL ]=out ["mid_price"]/out ["spot"]

    return out 

def apply_filters (df :pd .DataFrame )->pd .DataFrame :

    n_start =len (df )
    masks :dict [str ,pd .Series ]={}

    masks ["zero_bid"]=df ["bid"]>0 
    masks ["zero_ask"]=df ["ask"]>0 
    masks ["pos_mid"]=df ["mid_price"]>0 
    masks ["pos_sigma"]=df ["sigma"]>0 
    masks ["finite_sigma"]=np .isfinite (df ["sigma"])
    masks ["min_T"]=df ["days_to_expiry"]>=MIN_T_DAYS 
    masks ["moneyness"]=(
    (df ["moneyness"]>=MONEYNESS_BOUNDS [0 ])
    &(df ["moneyness"]<=MONEYNESS_BOUNDS [1 ])
    )
    masks ["spread_frac"]=(df ["spread"]/df ["mid_price"])<=MAX_SPREAD_FRAC 
    masks ["pos_target"]=df [TARGET_COL ]>0 
    masks ["finite_target"]=np .isfinite (df [TARGET_COL ])

    combined =pd .Series (True ,index =df .index )
    for name ,mask in masks .items ():
        rejected =(~mask ).sum ()
        if rejected :
            logger .debug ("Filter %-20s removes %d rows",name ,rejected )
        combined &=mask 

    result =df [combined ].copy ()
    logger .info (
    "Filtered: %d -> %d rows  (%d removed)",n_start ,len (result ),n_start -len (result )
    )
    return result 

def time_split (
df :pd .DataFrame ,
val_frac :float =0.10 ,
test_frac :float =0.10 ,
)->tuple [pd .DataFrame ,pd .DataFrame ,pd .DataFrame ]:

    df_sorted =df .sort_values ("fetch_date").reset_index (drop =True )
    n =len (df_sorted )
    n_test =max (1 ,int (n *test_frac ))
    n_val =max (1 ,int (n *val_frac ))
    n_train =n -n_val -n_test 

    train =df_sorted .iloc [:n_train ]
    val =df_sorted .iloc [n_train :n_train +n_val ]
    test =df_sorted .iloc [n_train +n_val :]

    logger .info ("Split: train=%d  val=%d  test=%d",len (train ),len (val ),len (test ))
    return train ,val ,test 

def preprocess (
input_path :Path ,
output_path :Path ,
*,
val_frac :float =0.10 ,
test_frac :float =0.10 ,
)->dict [str ,pd .DataFrame ]:

    logger .info ("Loading raw data from %s",input_path )
    raw =pd .read_parquet (input_path )
    logger .info ("Raw rows: %d",len (raw ))

    df =build_features (raw )
    df =apply_filters (df )

    keep_cols =FEATURE_COLS +[
    TARGET_COL ,
    "contractSymbol",
    "option_type",
    "expiry",
    "strike",
    "spot",
    "bid",
    "ask",
    "mid_price",
    "spread",
    "days_to_expiry",
    "fetch_date",
    "symbol",
    "impliedVolatility",
    "risk_free_rate",
    "volume",
    ]

    keep_cols_deduped =list (dict .fromkeys (keep_cols ))
    df =df [[c for c in keep_cols_deduped if c in df .columns ]]

    train ,val ,test =time_split (df ,val_frac =val_frac ,test_frac =test_frac )

    train =train .copy ();train ["split"]="train"
    val =val .copy ();val ["split"]="val"
    test =test .copy ();test ["split"]="test"

    combined =pd .concat ([train ,val ,test ],ignore_index =True )
    output_path .parent .mkdir (parents =True ,exist_ok =True )
    combined .to_parquet (output_path ,index =False )
    logger .info ("Saved processed data → %s",output_path )

    return {"train":train ,"val":val ,"test":test }

def load_split (processed_path :Path ,split :str )->pd .DataFrame :

    df =pd .read_parquet (processed_path )
    return df [df ["split"]==split ].reset_index (drop =True )

def _build_parser ()->argparse .ArgumentParser :
    p =argparse .ArgumentParser (description ="Preprocess raw options data.")
    p .add_argument ("--input",default ="data/raw.parquet")
    p .add_argument ("--output",default ="data/processed.parquet")
    p .add_argument ("--val-frac",type =float ,default =0.10 )
    p .add_argument ("--test-frac",type =float ,default =0.10 )
    p .add_argument ("--verbose",action ="store_true")
    return p 

def main (argv :list [str ]|None =None )->None :
    args =_build_parser ().parse_args (argv )
    logging .basicConfig (
    level =logging .DEBUG if args .verbose else logging .INFO ,
    format ="%(asctime)s %(levelname)s %(message)s",
    stream =sys .stdout ,
    )
    preprocess (
    input_path =Path (args .input ),
    output_path =Path (args .output ),
    val_frac =args .val_frac ,
    test_frac =args .test_frac ,
    )

if __name__ =="__main__":
    main ()
