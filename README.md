# Trav-AI

Trav-AI är ett lokalt Streamlit-verktyg för insamling och historisk analys av travdata. Det skapar inte spelkuponger eller placerar spel.

## Installation på Windows

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

ATG:s racinginfo-API är odokumenterat och kan ändras. Kontrollera data mot officiella källor och utvärdera modeller på separat testdata innan några slutsatser dras.


## Importera alla svenska travlopp

För att bygga historik från samtliga svenska travdagar (inte bara V75/V85):

```bash
python import_all_races.py
```

Standardintervallet är de senaste 365 dagarna, med två dagars marginal för att resultaten ska hinna bli klara. Importen hämtar kalendern och därefter varje svenskt travlopp via ATG:s racinginfo-endpoint. Den kan avbrytas och köras igen; lopp som redan finns hoppas över.

Ange ett eget datumintervall vid behov:

```bash
python import_all_races.py --start 2026-01-01 --end 2026-12-14
```

Kontrollera därefter datan med:

```bash
python audit_data.py
python coverage_audit.py
```

ATG:s racinginfo-API är odokumenterat och kan ändras. Importen är avsedd för försiktig historisk analys, med låg anropstakt.
