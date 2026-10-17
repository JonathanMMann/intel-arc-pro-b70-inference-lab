# Bonsai 2 server cache benchmark

Endpoint: http://127.0.0.1:8097/v1/chat/completions  
Repetitions: 5

| scenario | cache tokens | newly evaluated prompt tokens | prompt tok/s | decode tok/s | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| cold | 0.0 | 1552.0 | 539.36 | 48.30 | 65.4% |
| populate | 1530.0 | 30.0 | 33.42 | 60.09 | 78.3% |
| cached | 1530.0 | 29.0 | 32.45 | 64.69 | 86.4% |

Cached request evaluates 1.87% as many prompt tokens as the cold request.
