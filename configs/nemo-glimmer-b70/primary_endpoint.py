"""Match a local LiteLLM primary backend without modifying the gateway."""
from dataclasses import dataclass, field
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit


@dataclass(frozen=True)
class PrimaryEndpoint:
    config: Path
    port: int
    model: str
    key: str = field(repr=False)

    def metadata(self):
        return {'gateway_config': str(self.config), 'port': self.port,
                'request_model': self.model, 'gateway_modified': False}


def read_primary(workspace, explicit=None, isolated=False):
    if isolated:
        if explicit:
            raise ValueError('--isolated and --primary-config cannot be combined')
        return None
    configured = explicit or os.environ.get('B70_PRIMARY_CONFIG')
    path = Path(configured).expanduser().resolve() if configured else (
        Path(workspace).parent/'bonsai/bonsai-rtx3080/litellm-gateway.yaml')
    if not path.is_file():
        if configured:
            raise ValueError('Primary gateway configuration file is missing')
        return None
    try:
        import yaml
    except ImportError:
        raise RuntimeError('Install PyYAML to read the existing primary route, or use --isolated') from None
    try:
        data = yaml.safe_load(path.read_text())
        routes = [row['litellm_params'] for row in data['model_list']
                  if row.get('model_name') == 'primary']
        if len(routes) != 1:
            raise ValueError()
        route = routes[0]
        base = urlsplit(route['api_base'])
        model = route['model']
        key = route['api_key']
        if isinstance(key, str) and key.startswith('os.environ/'):
            key = os.environ.get(key.split('/', 1)[1])
        if (base.scheme != 'http' or base.hostname != '127.0.0.1'
                or base.path.rstrip('/') != '/v1' or base.query or base.fragment
                or base.username or base.password or not base.port
                or not isinstance(model, str) or not model.startswith('openai/')
                or not isinstance(key, str) or not key.strip() or '\n' in key or '\r' in key):
            raise ValueError()
        model = model.removeprefix('openai/')
        if not model or ',' in model or any(c.isspace() for c in model):
            raise ValueError()
        return PrimaryEndpoint(path.resolve(), base.port, model, key)
    except Exception:
        # Parser errors can contain the credential-bearing source line.
        raise ValueError('Primary must have one local OpenAI route with an available backend credential') from None


def launch_settings(profile, primary):
    """Keep the native endpoint and identity; also bind the gateway's endpoint."""
    ports = [profile['port']]
    arguments = list(profile['args'])
    if primary:
        if not profile.get('auth'):
            raise ValueError('Primary integration requires a file-authenticated profile')
        if primary.port not in ports:
            ports.append(primary.port)
        # xe-serve accepts the request model independently of its display name.
        # B-Line validates it and provides a separate alias option.
        if profile['container'] == 'b70-glimmer' and primary.model != profile['model']:
            if '--model-alias' in arguments:
                index = arguments.index('--model-alias') + 1
                aliases = arguments[index].split(',')
                if primary.model not in aliases:
                    arguments[index] += ',' + primary.model
            else:
                arguments += ['--model-alias', primary.model]
    return ports, arguments


def install_key(path, key):
    """Atomically install a private key without writing it into command receipts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.api-key-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(key + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
