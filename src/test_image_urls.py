import pandas as pd
import requests

df = pd.read_csv("dataset/train.csv")

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0"
})

print("\nTesting 10 training image URLs...\n")

for _, row in df.iloc[1000:1010].iterrows():

    try:
        response = session.get(
            row["image_url"],
            timeout=10
        )

        print(
            row["id"],
            "| Status:", response.status_code,
            "| Type:", response.headers.get("Content-Type"),
            "| Size:", len(response.content)
        )

    except Exception as error:
        print(row["id"], "| Error:", str(error)[:100])

print("\nTesting completed.")