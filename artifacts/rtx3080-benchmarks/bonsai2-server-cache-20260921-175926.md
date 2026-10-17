# Bonsai 2 server cache benchmark

Endpoint: http://127.0.0.1:8098/v1/chat/completions  
Repetitions: 5

| scenario | cache tokens | newly evaluated prompt tokens | prefill ms | prompt tok/s | decode tok/s | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 0.0 | 1552.0 | 2671.33 | 582.75 | 48.14 | 65.4% |
| populate | 1530.0 | 30.0 | 865.42 | 34.67 | 59.96 | 78.3% |
| cached | 1530.0 | 29.0 | 864.95 | 33.53 | 64.41 | 86.4% |

Cached request evaluates 1.87% as many prompt tokens as the cold request.
