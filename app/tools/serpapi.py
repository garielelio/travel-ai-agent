import serpapi
import os
import logging
from helper import logger

serpapi_client = serpapi.Client(api_key=os.getenv("SERPAPI_API_KEY"))

def serpapi_search(params: dict, timeout: float = 30) -> dict:
    """
        Call serpapi and get JSON results.
    """
    
    results = serpapi_client.search(params, timeout=timeout)
    return results.as_dict() if hasattr(results, "as_dict") else dict(results)

