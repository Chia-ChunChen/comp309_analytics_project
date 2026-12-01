# Bicycle Thefts Open Data — Column Dictionary

This document explains all **35 original columns** in `Bicycle_Thefts_Open_Data_-8919999175893776292.csv` (Toronto Police Service), plus the **3 derived columns** created in `Group5_CheckPoint2.py`.

---

## 1\. Record Identifiers

| Column Name | Data Type | Description |
| :---- | :---- | :---- |
| `OBJECTID` | `int64` | Auto-incrementing unique row identifier in the database. |
| `EVENT_UNIQUE_ID` | `object` | Unique police occurrence/case ID assigned to the theft event (e.g., `GO-20141261431`). |

---

## 2\. Occurrence Date & Time (When the theft happened)

| Column Name | Data Type | Description |
| :---- | :---- | :---- |
| `OCC_DATE` | `object` | Full date and timestamp when the theft occurred. |
| `OCC_YEAR` | `int64` | Year the theft occurred. |
| `OCC_MONTH` | `object` | Month name the theft occurred (e.g., `January`, `July`). |
| `OCC_DOW` | `object` | Day of the week the theft occurred (e.g., `Wednesday`). |
| `OCC_DAY` | `int64` | Day of the month the theft occurred (`1`–`31`). |
| `OCC_DOY` | `int64` | Day of the year the theft occurred (`1`–`366`). |
| `OCC_HOUR` | `int64` | Hour of the day the theft occurred (`0`–`23`). |

---

## 3\. Report Date & Time (When the theft was reported to police)

| Column Name | Data Type | Description |
| :---- | :---- | :---- |
| `REPORT_DATE` | `object` | Full date and timestamp when the incident was reported. |
| `REPORT_YEAR` | `int64` | Year the incident was reported. |
| `REPORT_MONTH` | `object` | Month name the incident was reported. |
| `REPORT_DOW` | `object` | Day of the week the incident was reported. |
| `REPORT_DAY` | `int64` | Day of the month the incident was reported (`1`–`31`). |
| `REPORT_DOY` | `int64` | Day of the year the incident was reported (`1`–`366`). |
| `REPORT_HOUR` | `int64` | Hour of the day the incident was reported (`0`–`23`). |

---

## 4\. Location & Police Jurisdiction

| Column Name | Data Type | Description |
| :---- | :---- | :---- |
| `DIVISION` | `object` | Toronto Police Service division code responsible for the area (e.g., `D14`, `D52`). |
| `LOCATION_TYPE` | `object` | Detailed description of the location (e.g., `Apartment (Rooming House, Condo)`). |
| `PREMISES_TYPE` | `object` | Broad category of the premises (e.g., `Outside`, `Apartment`, `House`, `Commercial`, `Transit`, `Educational`, `Other`). |
| `HOOD_158` | `object` | Neighbourhood ID based on Toronto's updated **158-neighbourhood** boundary system. |
| `NEIGHBOURHOOD_158` | `object` | Neighbourhood name and ID under the 158-neighbourhood system (e.g., `South Parkdale (85)`). |
| `HOOD_140` | `object` | Neighbourhood ID based on Toronto's older **140-neighbourhood** boundary system. |
| `NEIGHBOURHOOD_140` | `object` | Neighbourhood name and ID under the 140-neighbourhood system. |

---

## 5\. Bicycle Attributes

| Column Name | Data Type | Description |
| :---- | :---- | :---- |
| `BIKE_MAKE` | `object` | Manufacturer or brand of the bicycle (e.g., `TREK`, `SUPERCYCLE`). |
| `BIKE_MODEL` | `object` | Specific model name of the bicycle (high missing rate, \~40%). |
| `BIKE_TYPE` | `object` | Short code for the bicycle type (e.g., `MT` \= Mountain, `RG` \= Regular, `RC` \= Racer/Road, `BM` \= BMX, `EL` \= Electric, `OT` \= Other). |
| `BIKE_SPEED` | `float64` | Number of gears/speeds on the bicycle. |
| `BIKE_COLOUR` | `object` | Colour code of the bicycle (e.g., `BLK` \= Black). |
| `BIKE_COST` | `float64` | Reported monetary value of the bicycle in Canadian dollars (\$). |

---

## 6\. Case Status & Offence (Target & Leakage Check)

| Column Name | Data Type | Description |
| :---- | :---- | :---- |
| `STATUS` | `object` | **Target variable.** Current status of the bicycle: `STOLEN`, `RECOVERED`, or `UNKNOWN`. |
| `PRIMARY_OFFENCE` | `object` | Primary criminal offence recorded by police (e.g., `THEFT UNDER`, `B&E`, `PROPERTY - FOUND`). *Note: Some values cause Data Leakage.* |

---

## 7\. Geographic Coordinates

| Column Name | Data Type | Description |
| :---- | :---- | :---- |
| `LONG_WGS84` | `float64` | Longitude in WGS84 coordinate system (degrees). |
| `LAT_WGS84` | `float64` | Latitude in WGS84 coordinate system (degrees). |
| `x` | `float64` | Projected X coordinate (Web Mercator, directly redundant with `LONG_WGS84`). |
| `y` | `float64` | Projected Y coordinate (Web Mercator, directly redundant with `LAT_WGS84`). |

---

## 8\. Derived Columns Created in `Group5_CheckPoint2.py`

| Column Name | Data Type | Description |
| :---- | :---- | :---- |
| `IS_RECOVERED` | `int` | Binary version of `STATUS` (`1` \= `RECOVERED`, `0` \= `STOLEN`; `UNKNOWN` excluded). |
| `REPORT_DELAY_HOURS` | `int` | Number of hours between occurrence and reporting (normalized `REPORT_DATE - OCC_DATE` combined with `REPORT_HOUR - OCC_HOUR`). |
| `clust` | `int` | Geographic zone label (`0`–`3`) assigned by the K-Means clustering model in Step 6\. |

&nbsp;