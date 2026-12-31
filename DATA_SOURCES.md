# Data sources
No recording is included here. Please get the data from the original providers and follow their licences.

| Database | Where | Used for |
|---|---|---|
| PhysioNet/CinC Challenge 2018 v1.0.0 | physionet.org/content/challenge-2018, doi 10.22489/CinC.2018.049 | Training, calibration, test (974 patients) |
| St. Vincent's University Hospital / UCD | physionet.org/content/ucddb, doi 10.13026/C26C7D | Second hospital |
| Apnea-ECG | physionet.org/content/apnea-ecg, doi 10.1109/CIC.2000.898505 | Nights with an ECG only |
| MIT-BIH Polysomnographic | physionet.org/content/slpdb | Event detection |
| PSG-Audio v3 | Science Data Bank, doi 10.11922/sciencedb.00345 (CC BY 4.0) | Untouched external test |
| PSG-IPA v1.0.0 | physionet.org/content/psg-ipa, doi 10.13026/esx0-nw71 | Scorer variability |
| SHHS sample recording | see the paper | One home night |
| MIMIC-IV Waveform 0.1.0 | physionet.org/content/mimic4wdb, doi 10.13026/a2mw-f949 (Open Database License) | Timing of sensor dropout |

The files in `proj/results` hold derived values only: estimated event and sleep sums, the reference AHI, sleep time and the share of the night lost, under the public record numbers of the databases. Age and sex per record are not included. `mimic_loss.npz` holds only on/off patterns per minute with a running number for the person.
