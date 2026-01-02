import os
import requests
from typing import List, Dict
from earthengine import Initialize, ImageCollection
from newsapi import NewsApiClient

def initialize_earth_engine():
    try:
        Initialize()
    except Exception as e:
        print(f"Earth Engine initialization failed: {e}")

def get_satellite_image(company: str, location: List[float]) -> str:
    try:
        initialize_earth_engine()
        collection = ImageCollection('LANDSAT/LC08/C01/T1_TOA')
        image = collection.filterBounds(location).sort('CLOUD_COVER').first()
        image_url = image.getThumbURL({'dimensions': [512, 512]})
        return image_url
    except Exception as e:
        return f"Error fetching satellite image: {str(e)}"

def initialize_news_api():
    api_key = os.getenv('NEWSAPI_KEY', 'your_newsapi_key_here')
    return NewsApiClient(api_key=api_key)

def fetch_environmental_news(company: str) -> List[Dict]:
    try:
        newsapi = initialize_news_api()
        query = f"{company} environment OR {company} sustainability OR {company} ESG"
        response = newsapi.get_everything(q=query, language='en', sort_by='relevancy', page_size=10)
        return response.get('articles', [])
    except Exception as e:
        print(f"Error fetching news: {e}")
        return []
