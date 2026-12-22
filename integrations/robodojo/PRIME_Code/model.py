"""XPolicyLab policy server for PRIME_Code. The agent runs inside the simulator process (deploy.py), so the
server holds no model and only answers reset."""


class Model:
    def __init__(self, deploy_cfg):
        self.deploy_cfg = deploy_cfg

    def reset(self, *args, **kwargs):
        return None
