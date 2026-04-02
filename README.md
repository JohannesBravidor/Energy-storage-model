# Energy Storage Model Project

This project implements a simple energy storage model that simulates the dispatch of an energy storage system based on market price data. The model allows users to configure various parameters related to the energy storage system and visualize the results of the dispatch.

## Project Structure

```
energy_storage_model_project
├── energy_storage_model
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── plots.py
│   └── __main__.py
├── tests
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_model.py
│   └── test_plots.py
├── .gitignore
├── pyproject.toml
├── README.md
└── main.py
```

## Installation

To set up the project, clone the repository and install the required dependencies. You can use the following commands:

```bash
git clone <repository-url>
cd energy_storage_model_project
pip install -r requirements.txt
```

## Usage

To run the energy storage model, execute the `main.py` script:

```bash
python main.py
```

This will initialize the model with default parameters, run the dispatch logic, and save the results and plots in the `results` directory.

## Configuration

You can customize the energy storage model by modifying the parameters in the `StorageConfig` class located in `energy_storage_model/config.py`. The key parameters include:

- `power_mw`: Maximum power output of the storage system (in megawatts).
- `energy_mwh`: Total energy capacity of the storage system (in megawatt-hours).
- `round_trip_efficiency`: Efficiency of the energy storage system (as a decimal).
- `max_cycles_per_day`: Maximum number of charge/discharge cycles allowed per day.
- `initial_soc_mwh`: Initial state of charge of the storage system (in megawatt-hours).

## Testing

To run the tests for the project, navigate to the `tests` directory and execute:

```bash
pytest
```

This will run all unit tests defined in the `test_data.py`, `test_model.py`, and `test_plots.py` files.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.