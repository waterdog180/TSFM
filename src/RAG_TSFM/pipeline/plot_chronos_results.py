import logging
from pathlib import Path
from typing import Iterable, Optional

import datasets
import numpy as np
import pandas as pd
import torch
import typer
import yaml
from gluonts.dataset.split import split
from gluonts.itertools import batcher
from gluonts.model.forecast import SampleForecast
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from time_series_utils import augment_time_series, denormalize_predictions, normalize_context
import sys
import matplotlib.pyplot as plt
import os
from data_utils import plot_with_formatting

# Add the path to the folder containing the model to sys.path
from chronos_local import ChronosPipeline
from config_util import SYS_DEVICE,offset_alias_to_period_alias
from dataset_util import load_and_split_dataset

app = typer.Typer(pretty_exceptions_enable=False)

def generate_sample_forecasts(
    train_df,
    augment: bool,
    top_n: int,
    test_data_input: Iterable,
    pipeline: ChronosPipeline,
    prediction_length: int,
    batch_size: int,
    num_samples: int,
    **predict_kwargs,
):
    # Generate forecast samples
    forecast_samples = []
    for batch in tqdm(batcher(test_data_input, batch_size=batch_size)):
        context = [torch.tensor(entry["target"]) for entry in batch]

        if augment:
            context,mean_std_values = augment_time_series(train_df, pipeline, context, prediction_length, top_n)
        else:
            context,mean_std_values = normalize_context(context)
        
        prediction = pipeline.predict(
            context,
            prediction_length=prediction_length,
            num_samples=num_samples,
            limit_prediction_length=False,
            **predict_kwargs,
        ).cpu()
        prediction = denormalize_predictions(prediction, mean_std_values)
        forecast_samples.append(prediction)
        
    # Convert forecast samples into gluonts SampleForecast objects
    sample_forecasts = []
    forecast_samples = np.concatenate(forecast_samples)
       
    for item, ts in zip(forecast_samples, test_data_input):
        forecast_start_date = ts["start"] + len(ts["target"])
        sample_forecasts.append(
            SampleForecast(samples=item, start_date=forecast_start_date)
        )

    return sample_forecasts


@app.command()
def main(
    config_path: Path,
    chronos_model_id: str = "amazon/chronos-t5-base",
    device: str = SYS_DEVICE,
    torch_dtype: str = "bfloat16",
    batch_size: int = 75,
    num_samples: int = 20,
    temperature: Optional[float] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    augment: bool = False,
    top_n: int = 1,
):
    if isinstance(torch_dtype, str):
        torch_dtype = getattr(torch, torch_dtype)
    assert isinstance(torch_dtype, torch.dtype)

    # Load backtest configs
    with open(config_path) as fp:
        backtest_configs = yaml.safe_load(fp)

    for config in backtest_configs:
        pipeline = ChronosPipeline.from_pretrained(
        chronos_model_id,
        device_map=device,
        torch_dtype=torch_dtype,
        )

        dataset_name = config["name"]
        prediction_length = config["prediction_length"]
        
        logger.info(f"Loading {dataset_name}")
        _, test_data, train_df = load_and_split_dataset(backtest_config=config)

        logger.info(
            f"Generating forecasts for {dataset_name} "
            f"({len(test_data.input)} time series)"
        )
        baseline_sample_forecasts = generate_sample_forecasts(
            train_df,
            augment, 
            top_n,
            test_data.input,
            pipeline=pipeline,
            prediction_length=prediction_length,
            batch_size=batch_size,
            num_samples=num_samples,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        raf_sample_forecasts = generate_sample_forecasts(
            train_df,
            not augment, 
            top_n,
            test_data.input,
            pipeline=pipeline,
            prediction_length=prediction_length,
            batch_size=batch_size,
            num_samples=num_samples,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        true_values = []  
        past_values = []  
        past_time_values = []  
        true_time_values = []  

        for data_point in test_data.input:
            past_values.append(data_point['target'])  
            start_time = data_point['start']
            
            time_periods = pd.period_range(start=start_time, periods=len(data_point['target']), freq=start_time.freq)
            past_time_values.append(time_periods.to_timestamp())  

        
        for data_point in test_data.label:
            true_values.append(data_point['target'])  
            start_time = data_point['start']
            
            time_periods = pd.period_range(start=start_time, periods=len(data_point['target']), freq=start_time.freq)
            true_time_values.append(time_periods.to_timestamp())  # Convert to timestamps

        true_values = np.array(true_values)
        past_values = np.array(past_values)

        for idx, forecast in enumerate(baseline_sample_forecasts):

            baseline_forecast = np.mean(forecast.samples, axis=0)
            raf_forecast = np.mean(raf_sample_forecasts[idx].samples, axis=0)

            past_time = past_time_values[idx]
            true_time = true_time_values[idx]

            plot_save_dir = Path(f"paper_plots/{dataset_name}")
            plot_save_dir.mkdir(parents=True, exist_ok=True)
            
            _ = plot_with_formatting(
                dataset_name=dataset_name,         
                idx=idx,                           
                past_values=past_values[idx],    
                true_values=true_values[idx],      
                baseline_forecast=baseline_forecast,  
                retrieve_forecast=raf_forecast,     
                x_values=np.concatenate([past_time, true_time]),  
                plot_save_dir=str(plot_save_dir)      
            )

if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    logger = logging.getLogger("Chronos Plotting")
    logger.setLevel(logging.INFO)
    app()