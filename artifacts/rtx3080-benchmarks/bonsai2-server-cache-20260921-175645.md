# Bonsai 2 server cache benchmark

Endpoint: http://127.0.0.1:8097/v1/chat/completions  
Repetitions: 5

| scenario | cache tokens | newly evaluated prompt tokens | prefill ms | prompt tok/s | decode tok/s | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 0.0 | 1552.0 | 2852.28 | 544.13 | 55.17 | 65.4% |
| populate | 1530.0 | 30.0 | 865.71 | 34.65 | 60.02 | 78.3% |
| cached | 1530.0 | 29.0 | 864.73 | 33.54 | 64.61 | 86.4% |

Cached request evaluates 1.87% as many prompt tokens as the cold request.
