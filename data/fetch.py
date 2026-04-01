from __future__ import annotations 

import argparse 
import datetime 
import logging 
import sys 
import time 
from pathlib import Path 

import pandas as pd 
import yfinance as yf 

logger =logging .getLogger (__name__ )

def fetch_risk_free_rate ()->float :

    try :
        irx =yf .Ticker ("^IRX")
        hist =irx .history (period ="5d")
        if hist .empty :
            logger .warning ("^IRX history empty; using fallback r=0.05")
            return 0.05 
        rate =float (hist ["Close"].dropna ().iloc [-1 ])/100.0 
        logger .info ("Risk-free rate (^IRX): %.4f",rate )
        return rate 
    except Exception as exc :
        logger .warning ("Could not fetch ^IRX (%s); using fallback r=0.05",exc )
        return 0.05 

def fetch_spot_price (ticker :yf .Ticker ,symbol :str )->float :

    hist =ticker .history (period ="2d")
    if hist .empty :
        raise RuntimeError (f"No price history available for {symbol !r }")
    return float (hist ["Close"].dropna ().iloc [-1 ])

def fetch_options_chain (
symbol :str ,
output_path :Path ,
*,
pause :float =0.5 ,
)->pd .DataFrame :

    ticker =yf .Ticker (symbol )
    expiries =ticker .options 

    if not expiries :
        raise RuntimeError (f"No option expiries found for {symbol !r }")

    logger .info ("Found %d expiry dates for %s",len (expiries ),symbol )

    spot =fetch_spot_price (ticker ,symbol )
    rfr =fetch_risk_free_rate ()
    today =datetime .date .today ()
    fetch_date =str (today )

    frames :list [pd .DataFrame ]=[]

    for expiry in expiries :
        exp_date =datetime .date .fromisoformat (expiry )
        if exp_date <=today :

            continue 

        try :
            chain =ticker .option_chain (expiry )
        except Exception as exc :
            logger .warning ("Skipping expiry %s: %s",expiry ,exc )
            time .sleep (pause )
            continue 

        for df ,opt_type in [(chain .calls ,"call"),(chain .puts ,"put")]:
            if df .empty :
                continue 
            df =df .copy ()
            df ["option_type"]=opt_type 
            df ["expiry"]=expiry 
            df ["spot"]=spot 
            df ["risk_free_rate"]=rfr 
            df ["fetch_date"]=fetch_date 
            df ["symbol"]=symbol 
            frames .append (df )

        time .sleep (pause )

    if not frames :
        raise RuntimeError (f"No usable option rows fetched for {symbol !r }")

    raw =pd .concat (frames ,ignore_index =True )
    logger .info (
    "Fetched %d rows  (%d calls  %d puts)",
    len (raw ),
    (raw ["option_type"]=="call").sum (),
    (raw ["option_type"]=="put").sum (),
    )

    output_path .parent .mkdir (parents =True ,exist_ok =True )
    raw .to_parquet (output_path ,index =False )
    logger .info ("Saved raw data → %s",output_path )
    return raw 

def _build_parser ()->argparse .ArgumentParser :
    p =argparse .ArgumentParser (
    description ="Fetch options chain data from Yahoo Finance."
    )
    p .add_argument ("--ticker",default ="SPY",help ="Equity ticker symbol (default: SPY)")
    p .add_argument (
    "--output",
    default ="data/raw.parquet",
    help ="Output parquet file path (default: data/raw.parquet)",
    )
    p .add_argument ("--pause",type =float ,default =0.5 ,help ="Pause between requests (s)")
    p .add_argument ("--verbose",action ="store_true")
    return p 

def main (argv :list [str ]|None =None )->None :
    args =_build_parser ().parse_args (argv )
    logging .basicConfig (
    level =logging .DEBUG if args .verbose else logging .INFO ,
    format ="%(asctime)s %(levelname)s %(message)s",
    stream =sys .stdout ,
    )
    fetch_options_chain (
    symbol =args .ticker .upper (),
    output_path =Path (args .output ),
    pause =args .pause ,
    )

if __name__ =="__main__":
    main ()
