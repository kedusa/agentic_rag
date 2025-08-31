import os
import requests
from typing import Dict, Optional
from crewai_tools import BaseTool
from pydantic import BaseModel, Field

class FireCrawlWebSearchTool(BaseTool):
    name: str = "Search the internet"
    description: str = "A tool that can be used to search the internet with a search_query."
    api_key: Optional[str] = Field(default=os.getenv("fc-b2ad77f9f82b4c5da6b8e68517f0f5b2"))

    class InputSchema(BaseModel):
        search_query: str = Field(
            description="Mandatory search query you want to use to search the internet"
        )

    def _execute(self, search_query: str) -> str:
        try:
            headers = {
                "x-api-key": self.api_key,
                "Content-Type": "application/json"
            }
            
            url = "https://api.firecrawl.dev/search"
            payload = {"query": search_query, "num_results": 8}
            
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            
            results = response.json()
            formatted_results = "\nSearch results:"
            
            for result in results:
                formatted_results += f"\nTitle: {result.get('title', 'No title')}\n"
                formatted_results += f"Link: {result.get('url', 'No URL')}\n"
                formatted_results += f"Snippet: {result.get('snippet', 'No snippet')}\n"
                formatted_results += "---\n"
            
            return formatted_results

        except requests.exceptions.RequestException as e:
            return f"Error performing web search: {str(e)}"
            
class DocumentSearchTool(BaseTool):
    name: str = "DocumentSearchTool"
    description: str = "Search the document for the given query."
    file_path: str = None

    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path
        # Initialize document indexing here if needed
        
    class InputSchema(BaseModel):
        query: str = Field(
            description="Query to search the document."
        )

    def _execute(self, query: str) -> str:
        try:
            # Implement document search logic here
            # For now, returning a placeholder
            return f"Search results for query: {query}"
        except Exception as e:
            return f"Error searching document: {str(e)}"