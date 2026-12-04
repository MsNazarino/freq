"""
Фінальна таблиця тендерів Prozorro з мітками клієнтів банку (сегмент MNMP).

Запуск (після prozorro_export.py і prozorro_table.py):
    python prozorro_final.py

Що робить:
  1. Бере клієнтів MNMP з data.parquet (без арештів/блокувань) і лишає тих,
     хто є в active_primary (Active_clients_*.xlsx) — це активні клієнти MNMP.
  2. Бере summary.csv (учасники в лотах) + тендери без учасників з tenders.csv.
  3. Додає мітки: державний замовник / учасник, клієнт банку, активний тендер.
  4. Додає виручку за рік і дату реєстрації для замовника та учасника.
     Лишає лише учасників MNMP: виручка < MNMP_MAX_REVENUE.
  5. Лишає лише рядки з подією від PERIOD_START і рахує для кожного учасника
     суми пропозицій і перемог по місяцях і кварталах, кількість участей і перемог.

Результат (у prozorro_data/export/):
  prozorro_final.parquet (+ .csv)       — детальна таблиця
  participants_by_month.csv             — учасник × місяць
  participants_by_quarter.csv           — учасник × квартал
  buyers_by_month.csv                   — замовник × місяць
  buyers_by_quarter.csv                 — замовник × квартал
"""
import os
import re
import sys

import pandas as pd

# =================== НАЛАШТУВАННЯ ===================
DATA_MONTH = "2026_11"      # data.parquet
ARREST_MONTH = "2026_10"    # колонка NB_BLOCK_ARREST_{місяць}
ACTIVE_MONTH = "2026_09"    # active_primary

SEGMENT = "MNMP"

DATA_PATH = fr"M:\Controlling\Data_Science_Projects\Corp_Churn\Data\Processed\{DATA_MONTH}\data.parquet"
ACTIVE_PATH = fr"M:\Controlling\Data_Science_Projects\Activity\Active_clients_{ACTIVE_MONTH}.xlsx"
ACTIVE_SHEET = 0            # аркуш з active_primary: номер або назва, напр. "active_primary"

ARREST_COL = f"NB_BLOCK_ARREST_{ARREST_MONTH}"

PERIOD_START = "2025-01-01"  # у всі таблиці потрапляють лише рядки з подією від цієї дати

# Виручка
FIN_FILE = "df_2025_2026-01-01_2026-11-10.parquet"
FIN_PATH = fr"M:\Controlling\Data_Science_Projects\Financial_indicators_tool\{FIN_FILE}"
REVENUE_YEAR = "2025"        # лише для назви колонки
REVENUE_COL = "REVENUE_CUR"

# Фільтр MNMP за виручкою: лишаються лише учасники з REVENUE_CUR < MNMP_MAX_REVENUE
MNMP_MAX_REVENUE = 50_000
KEEP_UNKNOWN_REVENUE = False  # True = не відкидати учасників, для яких виручки немає у файлі

# Дата реєстрації
UBKI_PATH = r"C:\repo\data-science\Nazar Hnatyshyn\CORP\UBKI_v2_parser\uBKI_v3\ubki_v3.xlsx"
UBKI_CODE_COL = "ЄДРПОУ"
UBKI_DATE_COL = "Дата реєстрації"

ONLY_CLIENT_ROWS = False    # True = лишити тільки рядки, де клієнт банку — замовник або учасник
SAVE_CSV = True             # крім parquet зберегти ще й CSV (великий файл)
# ====================================================

BASE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(BASE, "prozorro_data", "export")

# Типи замовників Prozorro, які є державними/комунальними.
# "other" — юрособи, що купують через Prozorro добровільно (приватні);
# "special" — енергетика, ЖКГ тощо: бувають і приватні, тому їх визначаємо за назвою.
STATE_KINDS = {"authority", "central", "defense", "general", "social"}

STATE_NAME_RE = re.compile(
    r"ДЕРЖАВН|КОМУНАЛЬН|\bДП\b|\bКП\b|\bКНП\b|\bКЗ\b|\bКУ\b|\bКЗО\b|"
    r"ШКОЛ|ЛІЦЕЙ|ГІМНАЗІ|ДОШКІЛЬН|ДИТЯЧИЙ САДОК|ЯСЛА|САДОК|"
    r"УНІВЕРСИТЕТ|КОЛЕДЖ|ТЕХНІКУМ|УЧИЛИЩ|"
    r"ЛІКАРН|ПОЛІКЛІНІК|АМБУЛАТОРІ|ПОЛОГОВИЙ|"
    r"МІСЬКА РАДА|СІЛЬСЬКА РАДА|СЕЛИЩНА РАДА|ОБЛАСНА РАДА|РАЙОННА РАДА|"
    r"ВІЙСЬКОВА АДМІНІСТРАЦ|ДЕРЖАДМІНІСТРАЦ|МІНІСТЕРСТВ|ДЕПАРТАМЕНТ|УПРАВЛІННЯ|"
    r"ВІЙСЬКОВА ЧАСТИНА|ПОЛІЦІ|ПРОКУРАТУР|"
    r"ГОЛОВНЕ УПРАВЛІННЯ|ТЕРИТОРІАЛЬНИЙ ЦЕНТР|ЦЕНТР ПЕРВИННОЇ"
)
PRIVATE_NAME_RE = re.compile(
    r"^\s*(?:ТОВ|ТЗОВ|ТОВАРИСТВО З ОБМЕЖЕНОЮ|ФОП|ФІЗИЧНА ОСОБА|ПП\b|ПРИВАТНЕ ПІДПРИЄМСТВО|ПРАТ|ПАТ|АТ\b)"
)


def norm_code(s: pd.Series) -> pd.Series:
    """ЄДРПОУ/ІНН як рядок: без '.0', лише цифри, короткі доповнені нулями до 8."""
    s = s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    s = s.str.replace(r"\D", "", regex=True)
    s = s.where(s.str.len() > 0)
    return s.str.zfill(8)


def is_state_name(names: pd.Series) -> pd.Series:
    n = names.fillna("").astype(str).str.upper()
    return n.str.contains(STATE_NAME_RE) & ~n.str.contains(PRIVATE_NAME_RE)


def to_local_dt(s: pd.Series) -> pd.Series:
    """Дати Prozorro вже в київському часі ('2024-01-05T10:02:41+02:00') — беремо дату й час без зсуву."""
    s = s.astype("string").str.slice(0, 19)
    try:
        return pd.to_datetime(s, errors="coerce", format="ISO8601")
    except (TypeError, ValueError):          # старі версії pandas без format="ISO8601"
        return pd.to_datetime(s, errors="coerce")


# ---------- 1. Клієнти банку ----------
def load_clients() -> set:
    print("Клієнти: читаю data.parquet ...")
    try:
        df = pd.read_parquet(DATA_PATH, columns=["IDENTIFYCODE", "SEGMENT", ARREST_COL])
    except Exception as e:
        cols = pd.read_parquet(DATA_PATH).columns
        similar = [c for c in cols if "ARREST" in c.upper()]
        sys.exit(f"Не вдалося прочитати колонки з data.parquet ({e}).\n"
                 f"Колонки з ARREST у файлі: {similar}")

    df = df[df["SEGMENT"] == SEGMENT]
    df = df[(df[ARREST_COL] == 0) | df[ARREST_COL].isna()]
    clients = set(norm_code(df["IDENTIFYCODE"]).dropna())
    print(f"  {SEGMENT} без арештів ({ARREST_COL}): {len(clients)}")

    print("Клієнти: читаю active_primary ...")
    act = pd.read_excel(ACTIVE_PATH, sheet_name=ACTIVE_SHEET)
    if "INN" not in act.columns:
        sys.exit(f"У {ACTIVE_PATH} немає колонки INN. Колонки: {list(act.columns)}")
    if "SEGMENT" in act.columns:
        act = act[act["SEGMENT"] == SEGMENT]
    active = set(norm_code(act["INN"]).dropna())
    print(f"  в active_primary: {len(active)}")

    result = clients & active
    print(f"  активні клієнти {SEGMENT} (перетин): {len(result)}")
    return result


# ---------- 1б. Виручка та дата реєстрації ----------
def load_revenue() -> pd.Series:
    print("Виручка: читаю", os.path.basename(FIN_PATH), "...")
    try:
        f = pd.read_parquet(FIN_PATH, columns=["IDENTIFYCODE", REVENUE_COL])
    except Exception as e:
        print(f"  УВАГА: не вдалося прочитати виручку ({e}) — колонки будуть порожні")
        return pd.Series(dtype="float64")
    f["code"] = norm_code(f["IDENTIFYCODE"])
    rev = f.dropna(subset=["code"]).groupby("code")[REVENUE_COL].first()
    print(f"  компаній з виручкою: {rev.notna().sum()}")
    return rev


def load_reg_dates() -> pd.Series:
    print("Дата реєстрації: читаю", os.path.basename(UBKI_PATH), "...")
    try:
        u = pd.read_excel(UBKI_PATH, usecols=[UBKI_CODE_COL, UBKI_DATE_COL])
    except Exception as e:
        print(f"  УВАГА: не вдалося прочитати дату реєстрації ({e}) — колонки будуть порожні")
        return pd.Series(dtype="datetime64[ns]")
    u["code"] = norm_code(u[UBKI_CODE_COL])
    u["reg"] = pd.to_datetime(u[UBKI_DATE_COL], errors="coerce", dayfirst=True)
    reg = u.dropna(subset=["code"]).groupby("code")["reg"].first()
    print(f"  компаній з датою реєстрації: {reg.notna().sum()}")
    return reg


def add_company_info(df: pd.DataFrame, rev: pd.Series, reg: pd.Series) -> pd.DataFrame:
    for side in ("buyer", "participant"):
        df[f"{side}_revenue_{REVENUE_YEAR}"] = df[f"{side}_edrpou"].map(rev)
        df[f"{side}_reg_date"] = df[f"{side}_edrpou"].map(reg)
    return df


def filter_mnmp(df: pd.DataFrame) -> pd.DataFrame:
    """Лишає учасників сегмента MNMP (виручка < MNMP_MAX_REVENUE).
    Рядки без учасника (тендери, де учасників ще не видно) лишаються."""
    rev = df[f"participant_revenue_{REVENUE_YEAR}"]
    has_p = df["participant_edrpou"].notna()
    mnmp = rev < MNMP_MAX_REVENUE
    if KEEP_UNKNOWN_REVENUE:
        mnmp = mnmp | rev.isna()

    codes = df.loc[has_p, ["participant_edrpou"]].assign(rev=rev[has_p]).drop_duplicates("participant_edrpou")
    print("Фільтр MNMP за виручкою:")
    print(f"  учасників усього: {len(codes)}")
    print(f"  з виручкою < {MNMP_MAX_REVENUE}: {(codes['rev'] < MNMP_MAX_REVENUE).sum()}")
    print(f"  з виручкою >= {MNMP_MAX_REVENUE}: {(codes['rev'] >= MNMP_MAX_REVENUE).sum()} — відкинуто")
    print(f"  без виручки у файлі: {codes['rev'].isna().sum()} — "
          f"{'лишено' if KEEP_UNKNOWN_REVENUE else 'відкинуто'}")

    out = df[~has_p | mnmp].copy()
    print(f"  рядків: {len(df)} -> {len(out)}")
    return out


# ---------- 2. Тендери ----------
def load_tenders() -> pd.DataFrame:
    print("Тендери: читаю summary.csv і tenders.csv ...")
    codes = {"buyer_edrpou": "string", "participant_edrpou": "string", "lot_id": "string",
             "cpv": "string", "tenderID": "string"}
    s = pd.read_csv(os.path.join(EXP, "summary.csv"), dtype=codes)
    t = pd.read_csv(os.path.join(EXP, "tenders.csv"), dtype={**codes, "id": "string"},
                    usecols=["tenderID", "procurementMethodType", "mainProcurementCategory", "status",
                             "cpv", "cpv_description", "value_amount", "buyer_edrpou", "buyer_name",
                             "buyer_kind", "buyer_region", "date_created"])

    # тендери без жодного учасника (зокрема ті, що зараз приймають пропозиції — учасників ще не видно)
    no_part = t[~t["tenderID"].isin(s["tenderID"])].rename(
        columns={"value_amount": "expected_amount"}).drop(columns=["buyer_kind", "buyer_region"])
    print(f"  рядків з учасниками: {len(s)}, тендерів без учасників: {len(no_part)}")

    df = pd.concat([s, no_part], ignore_index=True)

    # дані замовника з tenders.csv для всіх рядків
    info = t[["tenderID", "buyer_kind", "buyer_region", "status"]].rename(columns={"status": "tender_status"})
    df = df.merge(info, on="tenderID", how="left")
    df["is_winner"] = df["is_winner"].eq(True).astype("int8")
    return df


# ---------- 3. Мітки ----------
def add_flags(df: pd.DataFrame, clients: set) -> pd.DataFrame:
    print("Мітки: держава, клієнти, активні тендери ...")
    df["buyer_edrpou"] = norm_code(df["buyer_edrpou"])
    df["participant_edrpou"] = norm_code(df["participant_edrpou"])

    df["buyer_is_state"] = (df["buyer_kind"].isin(STATE_KINDS) | is_state_name(df["buyer_name"])).astype("int8")

    # учасник державний: за назвою, або якщо цей ЄДРПОУ десь сам є державним замовником
    state_buyers = set(df.loc[df["buyer_kind"].isin(STATE_KINDS), "buyer_edrpou"].dropna())
    p_state = is_state_name(df["participant_name"]) | df["participant_edrpou"].isin(state_buyers)
    df["participant_is_state"] = (p_state & df["participant_edrpou"].notna()).astype("int8")
    df["participant_is_fop"] = (df["participant_edrpou"].str.len() == 10).fillna(False).astype("int8")

    df["buyer_is_client"] = df["buyer_edrpou"].isin(clients).astype("int8")
    df["participant_is_client"] = df["participant_edrpou"].isin(clients).astype("int8")

    status = df["status"].fillna(df["tender_status"]).fillna("")
    df["Active_Tender"] = status.str.startswith("active").astype("int8")
    return df


# ---------- 4. Періоди та суми ----------
def add_periods_and_sums(df: pd.DataFrame) -> pd.DataFrame:
    print("Періоди, фільтр за датою, суми по місяцях і кварталах ...")
    for c in ("date_created", "bid_date", "win_date"):
        df[c] = to_local_dt(df[c])

    # дата події: подання пропозиції; якщо пропозиції не було — визначення переможця; інакше створення тендера
    event = df["bid_date"].fillna(df["win_date"]).fillna(df["date_created"])
    df["month"] = event.dt.to_period("M").astype("string")
    df["quarter"] = event.dt.to_period("Q").astype("string")

    # лишаємо лише рядки з подією від PERIOD_START
    before = len(df)
    df = df[event >= pd.Timestamp(PERIOD_START)].copy()
    print(f"  рядків з {PERIOD_START}: {before} -> {len(df)}")

    has_p = df["participant_edrpou"].notna()
    df["win_amount_only"] = df["win_amount"].where(df["is_winner"] == 1)

    for period in ("month", "quarter"):
        g = df[has_p].groupby(["participant_edrpou", period])
        df.loc[has_p, f"participant_bid_sum_{period}"] = g["bid_amount"].transform("sum")
        df.loc[has_p, f"participant_win_sum_{period}"] = g["win_amount_only"].transform("sum")

    g = df[has_p].groupby("participant_edrpou")
    df.loc[has_p, "participant_n_participations"] = g["tenderID"].transform("size")
    df.loc[has_p, "participant_n_wins"] = g["is_winner"].transform("sum")
    for c in ("participant_n_participations", "participant_n_wins"):
        df[c] = df[c].astype("Int64")
    return df.drop(columns=["win_amount_only"])


def period_table(df: pd.DataFrame, period: str) -> pd.DataFrame:
    d = df[df["participant_edrpou"].notna()].copy()
    d["win_sum"] = d["win_amount"].where(d["is_winner"] == 1)
    out = d.groupby(["participant_edrpou", period], as_index=False).agg(
        participant_name=("participant_name", "first"),
        bid_sum=("bid_amount", "sum"),
        win_sum=("win_sum", "sum"),
        n_participations=("tenderID", "size"),
        n_wins=("is_winner", "sum"),
        participant_is_client=("participant_is_client", "max"),
        participant_is_state=("participant_is_state", "max"),
        participant_revenue=(f"participant_revenue_{REVENUE_YEAR}", "first"),
        participant_reg_date=("participant_reg_date", "first"),
    ).rename(columns={"participant_revenue": f"participant_revenue_{REVENUE_YEAR}"})
    return out.sort_values(["participant_edrpou", period])


def buyer_period_table(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Замовник × період. Спершу згортаємо до лотів (щоб очікувана сума лоту не множилась
    на кількість учасників), лот відносимо до періоду його першої події."""
    d = df.copy()
    d["lot_key"] = d["tenderID"].astype("string") + "|" + d["lot_id"].fillna("").astype("string")
    d["win_sum"] = d["win_amount"].where(d["is_winner"] == 1)
    d["has_participant"] = d["participant_edrpou"].notna().astype("int8")
    lots = d.groupby("lot_key", as_index=False).agg(
        buyer_edrpou=("buyer_edrpou", "first"),
        tenderID=("tenderID", "first"),
        period=(period, "min"),
        expected_amount=("expected_amount", "first"),
        win_sum=("win_sum", "sum"),
        has_winner=("is_winner", "max"),
        active=("Active_Tender", "max"),
        n_participations=("has_participant", "sum"),
    )
    out = lots.groupby(["buyer_edrpou", "period"], as_index=False).agg(
        n_tenders=("tenderID", "nunique"),
        n_lots=("lot_key", "size"),
        expected_sum=("expected_amount", "sum"),
        win_sum=("win_sum", "sum"),
        n_lots_with_winner=("has_winner", "sum"),
        n_active_lots=("active", "sum"),
        n_participations=("n_participations", "sum"),
    ).rename(columns={"period": period})

    info = d.groupby("buyer_edrpou", as_index=False).agg(
        buyer_name=("buyer_name", "first"),
        buyer_kind=("buyer_kind", "first"),
        buyer_region=("buyer_region", "first"),
        buyer_is_state=("buyer_is_state", "max"),
        buyer_is_client=("buyer_is_client", "max"),
        buyer_revenue=(f"buyer_revenue_{REVENUE_YEAR}", "first"),
        buyer_reg_date=("buyer_reg_date", "first"),
    ).rename(columns={"buyer_revenue": f"buyer_revenue_{REVENUE_YEAR}"})
    out = out.merge(info, on="buyer_edrpou", how="left")
    first = ["buyer_edrpou", period, "buyer_name"]
    out = out[first + [c for c in out.columns if c not in first]]
    return out.sort_values(["buyer_edrpou", period])


COLUMNS = [
    "tenderID", "lot_id", "procurementMethodType", "mainProcurementCategory", "status", "Active_Tender",
    # замовник
    "buyer_edrpou", "buyer_name", "buyer_kind", "buyer_region", "buyer_is_state", "buyer_is_client",
    f"buyer_revenue_{REVENUE_YEAR}", "buyer_reg_date",
    # учасник
    "participant_edrpou", "participant_name", "participant_is_state", "participant_is_fop",
    "participant_is_client", f"participant_revenue_{REVENUE_YEAR}", "participant_reg_date", "is_winner",
    # суми
    "expected_amount", "bid_amount", "win_amount",
    # дати та періоди
    "date_created", "bid_date", "win_date", "month", "quarter",
    # агрегати по учаснику
    "participant_bid_sum_month", "participant_win_sum_month",
    "participant_bid_sum_quarter", "participant_win_sum_quarter",
    "participant_n_participations", "participant_n_wins",
    # тип товару
    "cpv", "cpv_description", "quantity", "unit",
]


def main():
    clients = load_clients()
    rev = load_revenue()
    reg = load_reg_dates()
    df = load_tenders()
    df = add_flags(df, clients)
    df = add_company_info(df, rev, reg)
    df = filter_mnmp(df)
    df = add_periods_and_sums(df)
    df = df[COLUMNS]

    if ONLY_CLIENT_ROWS:
        df = df[(df["buyer_is_client"] == 1) | (df["participant_is_client"] == 1)]

    print("Зберігаю ...")
    df.to_parquet(os.path.join(EXP, "prozorro_final.parquet"), index=False)
    if SAVE_CSV:
        df.to_csv(os.path.join(EXP, "prozorro_final.csv"), index=False, encoding="utf-8-sig")
    period_table(df, "month").to_csv(os.path.join(EXP, "participants_by_month.csv"),
                                     index=False, encoding="utf-8-sig")
    period_table(df, "quarter").to_csv(os.path.join(EXP, "participants_by_quarter.csv"),
                                       index=False, encoding="utf-8-sig")
    buyer_period_table(df, "month").to_csv(os.path.join(EXP, "buyers_by_month.csv"),
                                           index=False, encoding="utf-8-sig")
    buyer_period_table(df, "quarter").to_csv(os.path.join(EXP, "buyers_by_quarter.csv"),
                                             index=False, encoding="utf-8-sig")

    print("\nГотово:")
    print(f"  рядків: {len(df)}, тендерів: {df['tenderID'].nunique()}")
    print(f"  тендерів з державним замовником: {df.loc[df.buyer_is_state == 1, 'tenderID'].nunique()}")
    print(f"  активних тендерів: {df.loc[df.Active_Tender == 1, 'tenderID'].nunique()}")
    print(f"  клієнтів банку серед учасників: {df.loc[df.participant_is_client == 1, 'participant_edrpou'].nunique()}")
    print(f"  клієнтів банку серед замовників: {df.loc[df.buyer_is_client == 1, 'buyer_edrpou'].nunique()}")


if __name__ == "__main__":
    main()
