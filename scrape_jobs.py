"""Collect public job-posting metadata. Salary is retained only when a numeric salary can be parsed."""
import re, json, time
from pathlib import Path
import requests
import pandas as pd

OUT = Path("data/raw_scraped_jobs.csv")
HEADERS = {"User-Agent": "StudentANNProject/1.0 (educational project)"}

def parse_salary(text):
    if not text: return None
    s = str(text).lower().replace(",", "")
    # Interpret explicit ranges such as "$80k-$120k", "80000 - 120000 USD".
    nums = re.findall(r"(\d+(?:\.\d+)?)\s*([kKmM]?)", s)
    vals=[]
    for n, suffix in nums:
        v=float(n)
        if suffix.lower()=="k": v*=1000
        elif suffix.lower()=="m": v*=1_000_000
        if v >= 1000: vals.append(v)
    return round(sum(vals)/len(vals), 2) if vals else None

def scrape_remoteok():
    url="https://remoteok.com/api"
    r=requests.get(url, headers=HEADERS, timeout=30); r.raise_for_status()
    payload=r.json()
    jobs=[]
    for item in payload:
        if not isinstance(item, dict) or not item.get("position"): continue
        salary=parse_salary(" ".join(str(item.get(k,"")) for k in ("salary","description")))
        jobs.append({
            "job_title": item.get("position"),
            "experience_years": None,
            "education": None,
            "skills": ", ".join(item.get("tags",[]) or []),
            "company_size": None,
            "employment_type": item.get("job_type") or "Full-time",
            "location": item.get("location") or "Remote",
            "salary_usd": salary,
            "company": item.get("company"),
            "source": "RemoteOK",
            "url": item.get("url")
        })
    return jobs

def scrape_weworkremotely():
    # Public RSS feed; salary fields are often absent, so salary_usd may be blank.
    import feedparser
    feeds=["https://weworkremotely.com/categories/remote-programming-jobs.rss",
           "https://weworkremotely.com/categories/remote-data-science-jobs.rss"]
    jobs=[]
    for feed_url in feeds:
        feed=feedparser.parse(feed_url)
        for entry in feed.entries:
            title=entry.get("title","")
            company, _, role=title.partition(":")
            summary=entry.get("summary","")
            jobs.append({"job_title":role.strip() or title, "experience_years":None,
                "education":None, "skills":"", "company_size":None, "employment_type":"Full-time",
                "location":"Remote", "salary_usd":parse_salary(summary), "company":company.strip(),
                "source":"We Work Remotely", "url":entry.get("link","")})
    return jobs

if __name__=="__main__":
    all_jobs=[]
    for name, fn in [("RemoteOK",scrape_remoteok),("We Work Remotely",scrape_weworkremotely)]:
        try:
            found=fn(); all_jobs.extend(found); print(f"{name}: collected {len(found)} postings")
        except Exception as e:
            print(f"{name} scraping skipped: {e}")
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(all_jobs).to_csv(OUT,index=False)
    print(f"Saved {len(all_jobs)} postings to {OUT}")
    print("Note: job-posting sources often omit salary. Use a public salary dataset for supervised ANN training.")
