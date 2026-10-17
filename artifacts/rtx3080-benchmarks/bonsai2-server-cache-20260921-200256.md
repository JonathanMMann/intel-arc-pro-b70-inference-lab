# Bonsai 2 server cache benchmark

Endpoint: http://127.0.0.1:8097/v1/chat/completions  
Repetitions: 5

| scenario | cache tokens | newly evaluated prompt tokens | prefill ms | prompt tok/s | decode tok/s | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 0.0 | 1552.0 | 2909.06 | 534.65 | 48.22 | 65.4% |
| populate | 1530.0 | 30.0 | 865.91 | 34.65 | 59.95 | 78.3% |
| cached | 1530.0 | 29.0 | 865.16 | 33.52 | 57.33 | 71.3% |

Cached request evaluates 1.87% as many prompt tokens as the cold request.
