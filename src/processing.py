from __future__ import annotations

import numpy as np
import pandas as pd
import phik
import os
from sqlalchemy import create_engine
from dotenv import load_dotenv

DEFAULT_CURRENCY_URL = (
    "https://code.s3.yandex.net/datasets/final_tickets_tenge_df.csv"
)

NOMINAL_COLUMNS = [
    "device_type_canonical",
    "currency_code",
    "event_type_main",
    "service_name",
    "region_name",
    "city_name",
]

DAYS_OF_WEEK = {
    0: "Понедельник",
    1: "Вторник",
    2: "Среда",
    3: "Четверг",
    4: "Пятница",
    5: "Суббота",
    6: "Воскресенье",
}

class DataProcessor:
    def __init__(self, data_path: str, currency_url = None):
        self.data_path = data_path
        self.currency_url = currency_url or DEFAULT_CURRENCY_URL

        self.df = None
        self.currency_df = None
        self.df_cleaned = None
        self.df_filtered = None
        self.df_profile = None
        self.df_profile_filtered = None

    def load_data(self):
        load_dotenv()

        db_host = os.getenv('DB_HOST')
        db_port = os.getenv('DB_PORT')
        db_name = os.getenv('DB_NAME')
        db_user = os.getenv('DB_USER')
        db_pass = os.getenv("DB_PWD")

        connection_string = 'postgresql+psycopg2://{}:{}@{}:{}/{}'.format(
            db_user,
            db_pass,
            db_host,
            db_port,
            db_name,
        )

        engine = create_engine(connection_string)
        query = '''
            WITH set_config_precode AS (
            SELECT set_config('synchronize_seqscans', 'off', true)
            )
            SELECT
            p.user_id,
            p.device_type_canonical,
            p.order_id,
            p.created_dt_msk,
            p.created_ts_msk,
            p.currency_code,
            p.revenue,
            p.tickets_count,
            extract('day' from created_dt_msk - LAG(created_dt_msk) OVER (
                    PARTITION BY user_id
                    ORDER BY created_dt_msk
                )) AS days_since_prev,
            p.event_id,
            e.event_name_code as event_name,
            e.event_type_main,
            p.service_name,
            r.region_name,
            c.city_name
            from afisha.purchases as p
            join afisha.events as e on e.event_id = p.event_id
            join afisha.city as c on c.city_id = e.city_id
            join afisha.regions as r on r.region_id = c.region_id
            where (device_type_canonical = 'mobile' or device_type_canonical = 'desktop') and event_type_main != 'фильм'
            order by user_id asc
        '''
        
        self.df = pd.read_sql_query(query, con=engine)

        for col in ("created_dt_msk", "created_ts_msk"):
            if col in self.df.columns:
                self.df[col] = pd.to_datetime(self.df[col], errors="coerce")

        return self.df

    def load_currency(self):
        self.currency_df = pd.read_csv(self.currency_url)
        self.currency_df["data"] = pd.to_datetime(self.currency_df["data"])
        self.currency_df["curs_for_one_tenge"] = self.currency_df["curs"] / 100
        return self.currency_df

    @staticmethod
    def _convert_kzt_to_rub(df):
        revenue_rub = np.full(len(df), np.nan, dtype=float)
        mask_rub = df["currency_code"] == "rub"
        mask_kzt = df["currency_code"] == "kzt"

        revenue_rub[mask_rub.values] = df.loc[mask_rub, "revenue"].values
        revenue_rub[mask_kzt.values] = (
            df.loc[mask_kzt, "revenue"].values * df.loc[mask_kzt, "curs_for_one_tenge"].values
        )
        return pd.Series(revenue_rub, index=df.index)

    def preprocess(self):
        df = self.df.copy()

        df["tickets_count"] = pd.to_numeric(df["tickets_count"], downcast="integer")
        df["days_since_prev"] = pd.to_numeric(df["days_since_prev"], errors="coerce")

        cols_for_check = [c for c in df.columns if c != "order_id"]
        df = df.drop_duplicates(subset=cols_for_check, keep="first").reset_index(drop=True)

        for col in NOMINAL_COLUMNS:
            if col in df.columns:
                df[col] = df[col].astype("string").str.lower().str.strip()

        df = df.merge(
            self.currency_df[["data", "curs_for_one_tenge"]],
            left_on="created_dt_msk",
            right_on="data",
            how="left",
        )
        df["revenue_rub"] = self._convert_kzt_to_rub(df)
        df = df.drop(columns=["data", "curs_for_one_tenge"])

        self.df_cleaned = df
        return self.df_cleaned

    def filter_outliers(self, quantile = 0.99):
        threshold = self.df_cleaned["revenue_rub"].quantile(quantile)
        self.df_filtered = self.df_cleaned[
            (self.df_cleaned["revenue_rub"] > 0)
            & (self.df_cleaned["revenue_rub"] < threshold)
        ].reset_index(drop=True)
        return self.df_filtered

    def create_user_profiles(self, quantile = 0.99):
        df = (
            self.df_filtered
            .sort_values(by=["user_id", "created_ts_msk"])
            .reset_index(drop=True)
        )

        profile = (
            df.groupby("user_id")
            .agg(
                first_order_date=("created_dt_msk", "min"),
                last_order_date=("created_ts_msk", "max"),
                first_order_device=("device_type_canonical", "first"),
                first_order_region=("region_name", "first"),
                first_event_type=("event_type_main", "first"),
                events_visited=("order_id", "count"),
                mean_revenue=("revenue_rub", "mean"),
                days_since_prev_mean=("days_since_prev", "mean"),
            ).reset_index()
        )

        profile["last_order_date"] = profile["last_order_date"].dt.date
        profile["is_two"] = (profile["events_visited"] >= 2).astype(int)
        profile["days_of_week"] = profile["first_order_date"].dt.dayofweek.map(
            DAYS_OF_WEEK
        )

        self.df_profile = profile

        threshold = profile["events_visited"].quantile(quantile)
        self.df_profile_filtered = profile[
            profile["events_visited"] < threshold
        ].reset_index(drop=True)

        return self.df_profile_filtered


    def retention_by_segment(self, segment_col, top_n = None):
        stats = (
            self.df_profile_filtered.groupby(segment_col)
            .agg(
                users=("user_id", "count"),
                retention=("is_two", "mean"),
            ).sort_values("users", ascending=False)
        )

        if top_n is not None:
            stats = stats.head(top_n)

        return stats

    def retention_by_day_of_week(self):
        order = list(DAYS_OF_WEEK.values())
        stats = (
            self.df_profile_filtered.groupby("days_of_week")
            .agg(
                users=("user_id", "count"),
                returned=("is_two", "sum"),
                retention=("is_two", "mean"),
            ).reindex(order).dropna(subset=["users"])
        )
        return stats

    def test_hypotheses(self):
        df = self.df_profile_filtered
        result: dict = {}

        # Гипотеза 1
        by_type = df.groupby("first_event_type")["is_two"].mean()

        sport_cat = next((c for c in by_type.index if "спорт" in c.lower()), None)
        concert_cat = next((c for c in by_type.index if "концерт" in c.lower()), None)

        h1_sport = float(by_type.get(sport_cat, np.nan)) if sport_cat else np.nan
        h1_concert = float(by_type.get(concert_cat, np.nan)) if concert_cat else np.nan

        result["h1_by_type"] = by_type.sort_values(ascending=False)
        result["h1_sport"] = h1_sport
        result["h1_concert"] = h1_concert
        result["h1_confirmed"] = (
            bool(h1_sport > h1_concert)
            if not (np.isnan(h1_sport) or np.isnan(h1_concert))
            else None
        )

        # Гипотеза 2
        by_region = (
            df.groupby("first_order_region")
            .agg(
                users=("user_id", "count"),
                retention=("is_two", "mean"),
            ).sort_values("users", ascending=False)
        )

        top10 = by_region.head(10)
        others = by_region.iloc[10:]

        result["h2_top10"] = top10
        result["h2_top10_mean"] = float(top10["retention"].mean())
        result["h2_others_mean"] = float(others["retention"].mean())

        result["h2_confirmed"] = result["h2_top10_mean"] > result["h2_others_mean"]

        return result

    def correlation_analysis(self):
        df = self.df_profile_filtered.copy()
        df["last_order_date"] = pd.to_datetime(df["last_order_date"])

        main_cols = [
            "first_order_device",
            "first_order_date",
            "last_order_date",
            "first_order_region",
            "first_event_type",
            "events_visited",
            "mean_revenue",
            "days_since_prev_mean",
            "days_of_week",
        ]
        interval_cols = [
            "events_visited",
            "mean_revenue",
            "days_since_prev_mean"
        ]

        return df[main_cols].phik_matrix(interval_cols=interval_cols)