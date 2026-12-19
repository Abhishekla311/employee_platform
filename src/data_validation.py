import pandera.pandas as pa
from pandera.errors import SchemaErrors

SCHEMA = pa.DataFrameSchema(
    {
        "name": pa.Column(str, pa.Check.str_length(min_value=1, max_value=100), nullable=False),
        "gender": pa.Column(str, pa.Check.isin(["Male", "Female"]), nullable=False),
        "age": pa.Column(int, pa.Check.in_range(min_value=18, max_value=100), nullable=False),
        "salary": pa.Column(float, pa.Check.greater_than_or_equal_to(0), nullable=False),
        "Transaction_id": pa.Column(str, pa.Check.str_length(min_value=1, max_value=50), unique=True, nullable=False),
        "Transactions": pa.Column(str, pa.Check.isin(["Yes", "No", "Failed"]), nullable=False),
        "Bank_status": pa.Column(
            str,
            pa.Check.isin(["SBI_BANK", "INDIAN_BANK", "PUNJAB_BANK", "PUNJAB_AND_SINDH_BANK", "Failed"]),
            nullable=False,
        ),
        "pf_number": pa.Column(str, nullable=True, required=False),
    },
    strict=True,
    coerce=True,
)

def validate(df):
    try:
        df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")].copy()
        if "Transaction_id" in df.columns:
            df["Transaction_id"] = df["Transaction_id"].astype(str).str.strip()
        if "pf_number" in df.columns:
            df["pf_number"] = df["pf_number"].astype(str).str.strip()
        return SCHEMA.validate(df, lazy=True)
    except SchemaErrors as err:
        raise ValueError(f"MLSecOps Schema Validation Failed:\n{err.failure_cases}") from err
