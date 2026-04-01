from __future__ import annotations 

import argparse 
import logging 
import os 
import sys 

sys .path .insert (0 ,os .path .dirname (os .path .abspath (__file__ )))

def _fetch_parser (sub ):
    p =sub .add_parser ("fetch",help ="Download options chain from Yahoo Finance.")
    p .add_argument ("--ticker",default ="SPY")
    p .add_argument ("--output",default ="data/raw.parquet")
    p .add_argument ("--pause",type =float ,default =0.5 )
    p .add_argument ("--verbose",action ="store_true")
    return p 

def _preprocess_parser (sub ):
    p =sub .add_parser ("preprocess",help ="Feature engineering and data splitting.")
    p .add_argument ("--input",default ="data/raw.parquet")
    p .add_argument ("--output",default ="data/processed.parquet")
    p .add_argument ("--val-frac",type =float ,default =0.10 )
    p .add_argument ("--test-frac",type =float ,default =0.10 )
    p .add_argument ("--verbose",action ="store_true")
    return p 

def _train_parser (sub ):
    p =sub .add_parser ("train",help ="Train the options pricing MLP.")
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
    p .add_argument ("--device",default ="auto")
    p .add_argument ("--verbose",action ="store_true")
    return p 

def _evaluate_parser (sub ):
    p =sub .add_parser ("evaluate",help ="Evaluate model vs CRR vs market on test set.")
    p .add_argument ("--processed",default ="data/processed.parquet")
    p .add_argument ("--checkpoint",default ="checkpoints/model_best.pt")
    p .add_argument ("--output",default ="outputs/mispricings.csv")
    p .add_argument ("--hidden-dim",type =int ,default =256 )
    p .add_argument ("--n-layers",type =int ,default =4 )
    p .add_argument ("--crr-steps",type =int ,default =200 )
    p .add_argument ("--top-n",type =int ,default =20 )
    p .add_argument ("--verbose",action ="store_true")
    return p 

def _greeks_parser (sub ):
    p =sub .add_parser ("greeks",help ="Compute numerical Greeks for a single option.")
    p .add_argument ("--checkpoint",default ="checkpoints/model_best.pt")
    p .add_argument ("--hidden-dim",type =int ,default =256 )
    p .add_argument ("--n-layers",type =int ,default =4 )
    p .add_argument ("--S",type =float ,required =True ,help ="Spot price ($)")
    p .add_argument ("--K",type =float ,required =True ,help ="Strike price ($)")
    p .add_argument ("--T",type =float ,required =True ,help ="Time to expiry (years)")
    p .add_argument ("--sigma",type =float ,required =True ,help ="Implied vol (e.g. 0.20)")
    p .add_argument ("--r",type =float ,default =0.05 ,help ="Risk-free rate (e.g. 0.05)")
    p .add_argument ("--type",dest ="option_type",default ="call",choices =["call","put"])
    p .add_argument ("--verbose",action ="store_true")
    return p 

def main ()->None :
    parser =argparse .ArgumentParser (
    prog ="options_nn",
    description ="Options pricing with neural networks.",
    formatter_class =argparse .RawDescriptionHelpFormatter ,
    epilog =__doc__ ,
    )
    sub =parser .add_subparsers (dest ="command",metavar ="COMMAND")
    sub .required =True 

    _fetch_parser (sub )
    _preprocess_parser (sub )
    _train_parser (sub )
    _evaluate_parser (sub )
    _greeks_parser (sub )

    args =parser .parse_args ()

    logging .basicConfig (
    level =logging .DEBUG if getattr (args ,"verbose",False )else logging .INFO ,
    format ="%(asctime)s %(levelname)s %(message)s",
    stream =sys .stdout ,
    )

    if args .command =="fetch":
        from pathlib import Path 
        from data .fetch import fetch_options_chain 
        fetch_options_chain (
        symbol =args .ticker .upper (),
        output_path =Path (args .output ),
        pause =args .pause ,
        )

    elif args .command =="preprocess":
        from pathlib import Path 
        from data .preprocess import preprocess 
        preprocess (
        input_path =Path (args .input ),
        output_path =Path (args .output ),
        val_frac =args .val_frac ,
        test_frac =args .test_frac ,
        )

    elif args .command =="train":
        from pathlib import Path 
        from train import train 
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

    elif args .command =="evaluate":
        from pathlib import Path 
        from evaluate import evaluate 
        evaluate (
        processed_path =Path (args .processed ),
        checkpoint =Path (args .checkpoint ),
        output_path =Path (args .output ),
        hidden_dim =args .hidden_dim ,
        n_layers =args .n_layers ,
        crr_steps =args .crr_steps ,
        top_n =args .top_n ,
        )

    elif args .command =="greeks":
        from pathlib import Path 
        from data .preprocess import FEATURE_COLS 
        from models .network import OptionsPricingNet 
        from greeks import compute_greeks 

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
        print (
        f"\nGreeks for {args .option_type .upper ()}  "
        f"S={args .S }  K={args .K }  T={args .T }y  sigma={args .sigma }  r={args .r }\n"
        )
        print (g )

if __name__ =="__main__":
    main ()
