# Bonsai 2 server cache benchmark

Endpoint: http://127.0.0.1:8097/v1/completions  
Repetitions: 5

| scenario | cache tokens | newly evaluated prompt tokens | prompt tok/s | decode tok/s | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| cold | 0.0 | 1499.0 | 657.10 | 0.00 | n/a |
| populate | 983.0 | 514.0 | 408.08 | 55.66 | 66.7% |
| cached | 983.0 | 514.0 | 408.28 | 0.00 | n/a |

Cached request evaluates 34.29% as many prompt tokens as the cold request.
