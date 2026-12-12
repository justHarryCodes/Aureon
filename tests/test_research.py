import httpx

from aureon.tools import WebResearcher, html_to_text

PAGE = """<html><head><style>.x{}</style><script>alert(1)</script></head>
<body><nav>Menu</nav><h1>Title</h1><p>First paragraph.</p><p>Second   one.</p></body></html>"""


def test_html_to_text_drops_scripts_and_navigation():
    text = html_to_text(PAGE)
    assert "alert" not in text and "Menu" not in text
    assert "Title" in text and "First paragraph." in text and "Second one." in text


def test_research_combines_results_and_page_text():
    def search(query, n):
        return [
            {"title": "A", "href": "https://a.test", "body": "snippet a"},
            {"title": "B", "href": "https://b.test", "body": "snippet b"},
            {"title": "no url"},
        ]

    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, html=PAGE, headers={"content-type": "text/html"})
        )
    )
    notes, urls = WebResearcher(search, client).research("test", read_pages=1)
    assert urls == ["https://a.test", "https://b.test"]
    assert "snippet b" in notes and "First paragraph." in notes


def test_search_failure_returns_nothing():
    def broken(query, n):
        raise RuntimeError("rate limited")

    notes, urls = WebResearcher(broken).research("x")
    assert urls == [] and "No web results" in notes
