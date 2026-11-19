import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

df = pd.read_csv("dataset/train.csv")

# Randomly select 200 records from across the dataset
sample = df.dropna(subset=["image_url"]).sample(
    n=200,
    random_state=42
)

def check_url(row):

    try:
        response = requests.get(
            row["image_url"],
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
            stream=True
        )

        status = response.status_code
        response.close()

        return status

    except Exception:
        return 0


results = []

print("\nChecking 200 randomly selected training URLs...\n")

with ThreadPoolExecutor(max_workers=12) as executor:

    futures = [
        executor.submit(check_url, row)
        for _, row in sample.iterrows()
    ]

    for future in tqdm(as_completed(futures), total=len(futures)):
        results.append(future.result())


print("\n========== AVAILABILITY REPORT ==========")

print("Total checked:", len(results))
print("HTTP 200:", results.count(200))
print("HTTP 404:", results.count(404))
print("HTTP 403:", results.count(403))
print("Other responses:", len([
    x for x in results if x not in (200, 403, 404)
]))

print("=========================================")