"""
PDF Section 12 - Therapeutic-Class Anomaly

Builds one table and saves it in data/faers.duckdb:
    class_anomaly_features:  one row per Drug x Outcome pair with the class anomaly feature C

PDF section 12 Specifies:
    C_AO = [ log(ROR_AO) - mean_class{log(ROR_O)} ] / SD_class{log(ROR_O)}
    "a high absolute class-anomaly score means the selected drug behaves differently from its
    therapeutic peers for the same outcome."

Rules we chose:
- The class mean and SD are taken over the drug's PEERS only (the other drugs in its class),
  not including the drug itself. That matches "therapeutic peers", and including the drug
  breaks for 2-drug classes (the score would always be +/-0.71 whatever the data).
- A peer counts if it also has this outcome as an eligible pair (3+ reports, section 6).
- At least MIN_PEERS (3) peers are needed. A standard deviation from only 2 peers is very
  unreliable: if the two peers happen to have almost the same ROR the SD is close to 0 and C
  explodes (with 2 peers C reached 68,937; with 3+ the largest is 130). So drugs alone in their
  class, drugs in 2- or 3-drug classes, and pairs with fewer than 3 eligible peers have no C.
- RORs are the curated_universe ones from section 8 (all years), the same comparator the
  embedding uses. SD is the sample standard deviation (n - 1), as in sections 9 and 10.

Requires pipeline/section8_signals.py to have been run first.
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"

MIN_PEERS = 3


# Open the database and check what we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
if "signal_features" not in tables:
    raise SystemExit("signal_features not found - run pipeline/section8_signals.py first.")


# Each pair's log(ROR) against the curated universe
con.execute("""
    CREATE OR REPLACE TEMP TABLE pair_log_ror AS
    SELECT canonical_drug, drug_class, pt, soc, ln(ror) AS log_ror
    FROM signal_features
    WHERE comparator = 'curated_universe'
""")


# Compare each pair with its peers for table class_anomaly_features
# The table is joined to itself: t = the target pair, p = a peer pair with the same class and
# the same outcome, but a different drug. GROUP BY then gives the peers' mean and SD.
# LEFT JOIN keeps pairs with no peers (their C is empty).
# NULLIF(sd, 0) avoids dividing by zero if all peers had exactly the same log(ROR).
con.execute(f"""
    CREATE OR REPLACE TABLE class_anomaly_features AS
    WITH peers AS (
        SELECT t.canonical_drug, t.pt,
               count(p.canonical_drug)  AS n_peers,
               avg(p.log_ror)           AS peer_mean_log_ror,
               stddev_samp(p.log_ror)   AS peer_sd_log_ror
        FROM pair_log_ror t
        LEFT JOIN pair_log_ror p
               ON p.drug_class = t.drug_class AND p.pt = t.pt AND p.canonical_drug <> t.canonical_drug
        GROUP BY t.canonical_drug, t.pt
    )
    SELECT t.canonical_drug, t.drug_class, t.pt, t.soc,
           t.log_ror,
           p.n_peers,
           p.peer_mean_log_ror,
           p.peer_sd_log_ror,
           CASE WHEN p.n_peers >= {MIN_PEERS}
                THEN (t.log_ror - p.peer_mean_log_ror) / NULLIF(p.peer_sd_log_ror, 0) END AS class_anomaly
    FROM pair_log_ror t
    JOIN peers p USING (canonical_drug, pt)
    ORDER BY t.canonical_drug, t.pt
""")


# Print a summary so we can check the results
print("class_anomaly_features: pairs with C, per class")
con.sql("""
    SELECT drug_class, count(DISTINCT canonical_drug) AS drugs, count(*) AS pairs,
           count(class_anomaly) AS with_c, round(100.0 * count(class_anomaly) / count(*), 1) AS pct_with_c
    FROM class_anomaly_features
    GROUP BY drug_class ORDER BY drugs DESC, drug_class
""").show(max_width=200)

print("Overall:")
con.sql("""
    SELECT count(*) AS pairs, count(class_anomaly) AS with_c,
           round(100.0 * count(class_anomaly) / count(*), 1) AS pct_with_c,
           round(quantile_cont(class_anomaly, 0.05), 2) AS c_p5, round(median(class_anomaly), 2) AS c_median,
           round(quantile_cont(class_anomaly, 0.95), 2) AS c_p95
    FROM class_anomaly_features
""").show()

# Statins and muscle pain: a class effect, so each statin should be near its peers (C near 0).
print("Example: statins x MYALGIA (a class effect)")
con.sql("""
    SELECT canonical_drug, round(exp(log_ror), 1) AS ror, n_peers,
           round(exp(peer_mean_log_ror), 1) AS peers_typical_ror, round(class_anomaly, 2) AS class_anomaly
    FROM class_anomaly_features
    WHERE drug_class = 'Statin' AND pt = 'MYALGIA'
    ORDER BY canonical_drug
""").show()

print("Most unusual for their class (with 50+ reports):")
con.sql("""
    SELECT c.canonical_drug, c.drug_class, c.pt, s.a AS reports, round(s.ror, 1) AS ror,
           round(exp(c.peer_mean_log_ror), 1) AS peers_typical_ror, c.n_peers,
           round(c.class_anomaly, 2) AS class_anomaly
    FROM class_anomaly_features c
    JOIN signal_features s ON s.canonical_drug = c.canonical_drug AND s.pt = c.pt
                          AND s.comparator = 'curated_universe'
    WHERE s.a >= 50 AND c.class_anomaly IS NOT NULL
    ORDER BY c.class_anomaly DESC
    LIMIT 8
""").show(max_width=200)

con.close()
print(f"Saved class_anomaly_features to {DATABASE_PATH}")
