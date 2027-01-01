#src/data_loader.py
import re
import numpy as np
import pandas as pd


def clean_name(value) -> str:
    return re.sub(r'[\\/:"*?<>|,\'.]', "_", str(value))


def normalize_site_id(value) -> str:
    if pd.isna(value):
        return "UnknownSite"

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null"}:
        return "UnknownSite"

    try:
        number = float(text)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
    except (ValueError, TypeError):
        pass

    return text


def clean_value(value):
    if isinstance(value, str):
        value = (
            value.replace("tr(", "")
            .replace(")", "")
            .replace("---", "")
            .replace("nd", "0")
            .strip()
        )

        if value == "":
            return np.nan

        try:
            return float(value)
        except ValueError:
            return np.nan

    return value


def read_csv_auto(uploaded_file) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "cp932"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError("CSVの文字コードを判定できません。")

def clean_value_user(val):
    if isinstance(val, str):
        val = val.replace("tr(", "").replace(")", "").replace("---", "").replace("nd", "0")
        try:
            return np.nan if val == "" else float(val)
        except (ValueError, TypeError):
            return np.nan
    return val

def load_data_shared(uploaded_file, default_site: str = "SingleSite") -> pd.DataFrame:
    df_all = None
    for enc in ("utf-8-sig", "utf-8", "cp932"):
        try:
            uploaded_file.seek(0)
            df_all = pd.read_csv(uploaded_file, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df_all is None:
        raise ValueError("CSVの文字コードを判定できませんでした（UTF-8 / cp932）。")

    df_all.columns = [str(c).strip() for c in df_all.columns]
    lower_map = {c.lower(): c for c in df_all.columns}

    for req in ("substance", "concentration"):
        if req not in lower_map:
            raise ValueError(f"必須列 '{req}' が見つかりません。現在の列: {list(df_all.columns)}")

    rename_map = {
        lower_map["substance"]: "substance",
        lower_map["concentration"]: "concentration",
    }
    if "year" in lower_map:
        rename_map[lower_map["year"]] = "year"
    if "detection_limit" in lower_map:
        rename_map[lower_map["detection_limit"]] = "detection_limit"

    # 多地点対応：site / location / station などの列名を吸収（無ければ単一地点扱い）
    for site_alias in ("site", "station", "location", "地点"):
        if site_alias in lower_map:
            rename_map[lower_map[site_alias]] = "site"
            break

    df_all = df_all.rename(columns=rename_map)
    if "site" not in df_all.columns:
        df_all["site"] = default_site

    df_all["site"] = df_all["site"].astype(str).str.strip()
    df_all["safe_site"] = df_all["site"].apply(clean_name)
    df_all["safe_substance"] = df_all["substance"].astype(str).apply(clean_name)

    df_all["concentration"] = df_all["concentration"].apply(clean_value_user)
    if "detection_limit" in df_all.columns:
        df_all["detection_limit"] = df_all["detection_limit"].apply(clean_value_user)
    else:
        df_all["detection_limit"] = np.nan

    has_dl = df_all["detection_limit"].notna()
    is_nondetect = has_dl & (df_all["concentration"] <= df_all["detection_limit"])
    df_all["concentration_sub"] = df_all["concentration"].copy()
    df_all.loc[is_nondetect, "concentration_sub"] = (
        df_all.loc[is_nondetect, "detection_limit"] / 2.0
    )

    df_all = df_all.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["concentration_sub", "concentration"]
    )
    return df_all

def load_data(uploaded_file, default_site="SingleSite") -> pd.DataFrame:
    df = read_csv_auto(uploaded_file)
    df.columns = [str(column).strip() for column in df.columns]

    lower_map = {column.lower(): column for column in df.columns}

    required = ("substance", "concentration", "year")
    missing = [column for column in required if column not in lower_map]

    if missing:
        raise ValueError(
            f"必須列がありません: {missing}\n"
            f"現在の列: {list(df.columns)}"
        )

    rename_map = {
        lower_map["substance"]: "substance",
        lower_map["concentration"]: "concentration",
        lower_map["year"]: "year",
    }

    if "detection_limit" in lower_map:
        rename_map[lower_map["detection_limit"]] = "detection_limit"

    for alias in ("site", "station", "location", "地点"):
        if alias in lower_map:
            rename_map[lower_map[alias]] = "site"
            break

    df = df.rename(columns=rename_map)

    if "site" not in df.columns:
        df["site"] = default_site

    df["site"] = df["site"].apply(normalize_site_id)
    df["substance"] = df["substance"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["concentration"] = df["concentration"].apply(clean_value)

    if "detection_limit" in df.columns:
        df["detection_limit"] = df["detection_limit"].apply(clean_value)
    else:
        df["detection_limit"] = np.nan

    detected = (
        df["detection_limit"].notna()
        & (df["concentration"] <= df["detection_limit"])
    )

    df["concentration_sub"] = df["concentration"]
    df.loc[detected, "concentration_sub"] = (
        df.loc[detected, "detection_limit"] / 2.0
    )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["substance", "site", "year", "concentration_sub"])

    df["year"] = df["year"].astype(int)
    df["safe_site"] = df["site"].apply(clean_name)
    df["safe_substance"] = df["substance"].apply(clean_name)

    return df


def load_site_master(master_file) -> pd.DataFrame:
    master = read_csv_auto(master_file)
    master.columns = [str(column).strip() for column in master.columns]

    lower_map = {column.lower(): column for column in master.columns}

    id_column = next(
        (
            lower_map[name]
            for name in ("site_id", "site", "id", "地点id", "地点コード")
            if name in lower_map
        ),
        None,
    )

    if id_column is None:
        raise ValueError("地点ID列が見つかりません。")

    rename_map = {id_column: "site_id"}

    for aliases, target in (
        (("site_name", "地点名", "名称"), "site_name"),
        (("water_area", "水域名", "海域", "水域"), "water_area"),
    ):
        for alias in aliases:
            if alias in lower_map:
                rename_map[lower_map[alias]] = target
                break

    master = master.rename(columns=rename_map)

    master["site_id"] = master["site_id"].apply(normalize_site_id)

    if "site_name" not in master.columns:
        master["site_name"] = master["site_id"]

    if "water_area" not in master.columns:
        master["water_area"] = ""

    return master[
        ["site_id", "site_name", "water_area"]
    ].drop_duplicates("site_id")


def attach_site_metadata(
    df: pd.DataFrame,
    master_df: pd.DataFrame | None = None,
    fallback_map: dict | None = None,
    label_style: str = "area_name_id",
) -> pd.DataFrame:
    result = df.copy()
    result["site_id"] = result["site"].apply(normalize_site_id)

    if master_df is not None:
        result = result.merge(master_df, on="site_id", how="left")
    else:
        result["site_name"] = np.nan
        result["water_area"] = np.nan

    fallback_map = fallback_map or {}

    result["site_name"] = result["site_name"].fillna(
        result["site_id"].map(
            lambda key: fallback_map.get(key, {}).get("site_name")
        )
    )

    result["water_area"] = result["water_area"].fillna(
        result["site_id"].map(
            lambda key: fallback_map.get(key, {}).get("water_area")
        )
    )

    result["site_name"] = result["site_name"].fillna(
        result["site_id"]
    ).astype(str)

    result["water_area"] = result["water_area"].fillna("").astype(str)

    def make_label(row):
        site_id = row["site_id"]
        site_name = row["site_name"].strip()
        water_area = row["water_area"].strip()

        if label_style == "name_only":
            return site_name

        if label_style == "id_name":
            return (
                f"{site_id}: {site_name}"
                if site_name != site_id
                else site_id
            )

        if water_area and site_name != site_id:
            return f"[{water_area}] {site_name} ({site_id})"

        if water_area:
            return f"[{water_area}] {site_id}"

        return (
            f"{site_name} ({site_id})"
            if site_name != site_id
            else site_id
        )

    result["site_label"] = result.apply(make_label, axis=1)

    return result