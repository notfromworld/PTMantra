import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_URL = 'https://rest.uniprot.org/uniprotkb'
ACCESSION = re.compile(r'(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-[1-9][0-9]*)?')


def request(path, accession=None):
    try:
        with urlopen(Request(BASE_URL + path, headers={'User-Agent': 'PTmantra'}), timeout=20) as response:
            return response.read().decode('utf-8')
    except HTTPError as error:
        if error.code in (400, 404, 410) and accession:
            raise ValueError(f'UniProtKB sequence {accession} is unavailable') from error
        if error.code == 400:
            raise ValueError('UniProtKB rejected the search query') from error
        if error.code == 429:
            raise ValueError('UniProtKB rate limit reached. Try again shortly.') from error
        raise ValueError(f'UniProtKB returned HTTP {error.code}') from error
    except (URLError, TimeoutError) as error:
        raise ValueError(f'Could not reach UniProtKB: {error}') from error


def search(query, limit):
    params = urlencode({
        'query': query,
        'format': 'tsv',
        'fields': 'accession,id,protein_name,organism_name,length,reviewed',
        'size': limit,
    })
    return request('/search?' + params)


def fetch(accession):
    accession = accession.strip().upper()
    if not ACCESSION.fullmatch(accession):
        raise ValueError('Expected a UniProtKB accession such as P04637 or P04637-2')
    return accession, request(f'/{accession}.fasta', accession)
