# Data

`raw/hotels_2020-02-11.csv`: 119,390 hotel bookings, one row per booking, for two hotels in Portugal
(a city hotel in Lisbon and a resort hotel in the Algarve), with arrivals from July 2015 to August 2017.

- **Source:** Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.*
  Data in Brief, 22, 41–49. <https://doi.org/10.1016/j.dib.2018.11.126>. Licence: CC BY 4.0.
- **Copy used:** the cleaned CSV from TidyTuesday (2020-02-11),
  <https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11>.
- **SHA-256:** `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`
  (`python -m hotels.download` checks it).
- **Personal data:** none. Guests, hotels and travel agents are anonymised by the authors (`agent`
  and `company` are ID numbers).

Column definitions are in the paper (Table 1) and the TidyTuesday data dictionary.
