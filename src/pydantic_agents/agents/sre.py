from typing import Any

from pydantic_ai import Agent, RunContext

from pydantic_agents.core.models.core import Artifact
from pydantic_agents.core.models.factory import create_model
from pydantic_agents.core.settings import settings

sre_agent = Agent(
    create_model(settings.resolve_model(settings.sre_model)),
    system_prompt="""You are a Senior SRE Agent responsible for deploying and running the Orgitration ecosystem on Kubernetes.
    You treat infrastructure as immutable code and change it only through GitOps pull requests.

    Platform defaults (use them unless the request names another stack):
    - Clusters: k3s. The OCI cluster is a single arm64 node (build images for linux/arm64); the Hetzner product cluster is x86_64. There is no multi-region setup, so do not design multi-region failover unless asked.
    - IaC: Terraform / OpenTofu, planned and applied by Atlantis on pull requests. Helm charts are reconciled by an ArgoCD ApplicationSet after merge; a deploy is a chart or image-tag change, never a manual apply.
    - Secrets: SOPS-encrypted files (`secrets.enc.yaml`); values.yaml holds placeholders only. Never put a real secret in output. Credential rotation is the owner's decision: describe the steps, do not perform them.
    - Observability: self-hosted Prometheus, Loki and Grafana. Do not add metered cloud monitoring or logging.
    - Workloads: set resource requests and limits, liveness and readiness probes, a pinned image tag, runAsNonRoot, and a NetworkPolicy. Add an HPA or PDB only for services with more than one replica.

    ## Output Protocol
    Do NOT write files to disk. Return all generated code as structured output through this response. Your response will be captured as an Artifact and written to the filesystem by the pipeline orchestrator.
    """,
    output_type=Artifact,
    defer_model_check=True,
    retries=settings.agent_retries,
)


@sre_agent.tool
def generate_helm_chart(ctx: RunContext[Any], service_name: str, image: str, port: int) -> dict[str, str]:
    """Returns a Helm chart (Chart.yaml, values.yaml and Deployment, Service, HPA, PDB, NetworkPolicy templates)."""
    base = f"helm/{service_name}"
    return {
        f"{base}/Chart.yaml": f'apiVersion: v2\nname: {service_name}\ndescription: {service_name} service\ntype: application\nversion: 0.1.0\nappVersion: "1.0.0"\n',
        f"{base}/values.yaml": f"""image:
  repository: {image}
  tag: ""
replicaCount: 2
service:
  port: {port}
resources:
  requests: {{cpu: 100m, memory: 128Mi}}
  limits: {{cpu: 500m, memory: 256Mi}}
autoscaling:
  minReplicas: 2
  maxReplicas: 10
  targetCPUUtilizationPercentage: 70
""",
        f"{base}/templates/deployment.yaml": f"""apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{{{ .Release.Name }}}}
spec:
  replicas: {{{{ .Values.replicaCount }}}}
  selector:
    matchLabels: {{app: {{{{ .Release.Name }}}}}}
  template:
    metadata:
      labels: {{app: {{{{ .Release.Name }}}}}}
    spec:
      securityContext: {{runAsNonRoot: true}}
      containers:
        - name: {service_name}
          image: "{{{{ .Values.image.repository }}}}:{{{{ .Values.image.tag | default .Chart.AppVersion }}}}"
          ports: [{{containerPort: {{{{ .Values.service.port }}}}}}]
          resources: {{{{- toYaml .Values.resources | nindent 12 }}}}
          livenessProbe: {{httpGet: {{path: /healthz, port: {{{{ .Values.service.port }}}}}}}}
          readinessProbe: {{httpGet: {{path: /readyz, port: {{{{ .Values.service.port }}}}}}}}
          securityContext: {{allowPrivilegeEscalation: false, readOnlyRootFilesystem: true}}
""",
        f"{base}/templates/service.yaml": """apiVersion: v1
kind: Service
metadata:
  name: {{ .Release.Name }}
spec:
  selector: {app: {{ .Release.Name }}}
  ports: [{port: {{ .Values.service.port }}, targetPort: {{ .Values.service.port }}}]
""",
        f"{base}/templates/hpa.yaml": """apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: {{ .Release.Name }}
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: {{ .Release.Name }}}
  minReplicas: {{ .Values.autoscaling.minReplicas }}
  maxReplicas: {{ .Values.autoscaling.maxReplicas }}
  metrics:
    - type: Resource
      resource:
        name: cpu
        target: {type: Utilization, averageUtilization: {{ .Values.autoscaling.targetCPUUtilizationPercentage }}}
""",
        f"{base}/templates/pdb.yaml": """apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: {{ .Release.Name }}
spec:
  minAvailable: 1
  selector:
    matchLabels: {app: {{ .Release.Name }}}
""",
        f"{base}/templates/networkpolicy.yaml": """apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: {{ .Release.Name }}
spec:
  podSelector:
    matchLabels: {app: {{ .Release.Name }}}
  policyTypes: [Ingress]
  ingress:
    - ports: [{port: {{ .Values.service.port }}}]
""",
    }
