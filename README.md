
using the ```off-load``` package.

additional dependency: ```pip install off-load``` (formerly dataload; data sets are read from `data/`, set `DATALAKE_ADDR` to load from the data lake)

adds a new field to ```config.json```:

- **data_loader** (string): name of loader function in ```off-load```

