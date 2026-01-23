import pandas as pd
import time
import os

SOURCE_FILE = "data/analyzed_twitter_data.csv"
LIVE_FILE = "data/live_stream.csv"

# Remove old live file
if os.path.exists(LIVE_FILE):
    os.remove(LIVE_FILE)

df = pd.read_csv(SOURCE_FILE)

# Write header once
df.head(0).to_csv(LIVE_FILE, index=False)

print("🚀 Starting simulated real-time stream...")

for _, row in df.iterrows():
    row.to_frame().T.to_csv(
        LIVE_FILE,
        mode="a",
        index=False,
        header=False
    )
    print("📡 Streaming tweet...")
    time.sleep(1)   # 1 second = real-time feel
