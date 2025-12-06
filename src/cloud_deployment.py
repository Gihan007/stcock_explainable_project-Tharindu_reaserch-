"""
Cloud Deployment and Auto-Scaling System
Provides enterprise-grade deployment, monitoring, and auto-scaling capabilities
"""

import os
import json
import docker
import boto3
import kubernetes
from kubernetes import client, config
from typing import Dict, List, Optional, Tuple
import logging
import time
from datetime import datetime, timedelta
import psutil
import requests
from flask import Flask, jsonify, request
import threading
import schedule
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DockerManager:
    """Docker container management"""

    def __init__(self):
        self.client = docker.from_env()

    def build_image(self, dockerfile_path: str, image_name: str, tag: str = "latest") -> bool:
        """Build Docker image"""
        try:
            image_tag = f"{image_name}:{tag}"
            self.client.images.build(
                path=dockerfile_path,
                tag=image_tag,
                rm=True
            )
            logger.info(f"Built image: {image_tag}")
            return True
        except Exception as e:
            logger.error(f"Failed to build image: {e}")
            return False

    def push_image(self, image_name: str, tag: str = "latest", registry: str = None) -> bool:
        """Push image to registry"""
        try:
            image_tag = f"{image_name}:{tag}"
            if registry:
                image_tag = f"{registry}/{image_tag}"

            self.client.images.push(image_tag)
            logger.info(f"Pushed image: {image_tag}")
            return True
        except Exception as e:
            logger.error(f"Failed to push image: {e}")
            return False

    def run_container(self, image_name: str, container_name: str,
                     ports: Dict[str, int] = None, environment: Dict[str, str] = None,
                     volumes: Dict[str, str] = None) -> Optional[str]:
        """Run a container"""
        try:
            container = self.client.containers.run(
                image_name,
                name=container_name,
                ports=ports,
                environment=environment,
                volumes=volumes,
                detach=True,
                restart_policy={"Name": "unless-stopped"}
            )
            logger.info(f"Started container: {container_name}")
            return container.id
        except Exception as e:
            logger.error(f"Failed to run container: {e}")
            return None

    def stop_container(self, container_name: str) -> bool:
        """Stop a container"""
        try:
            container = self.client.containers.get(container_name)
            container.stop()
            logger.info(f"Stopped container: {container_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to stop container: {e}")
            return False

    def get_container_stats(self, container_name: str) -> Optional[Dict]:
        """Get container statistics"""
        try:
            container = self.client.containers.get(container_name)
            stats = container.stats(stream=False)
            return stats
        except Exception as e:
            logger.error(f"Failed to get container stats: {e}")
            return None


class KubernetesManager:
    """Kubernetes cluster management"""

    def __init__(self, config_file: str = None):
        try:
            if config_file:
                config.load_kube_config(config_file)
            else:
                config.load_incluster_config()
            self.apps_v1 = client.AppsV1Api()
            self.core_v1 = client.CoreV1Api()
            self.networking_v1 = client.NetworkingV1Api()
        except Exception as e:
            logger.error(f"Failed to initialize Kubernetes client: {e}")
            raise

    def create_deployment(self, name: str, image: str, replicas: int = 1,
                         ports: List[Dict] = None, env_vars: Dict[str, str] = None,
                         namespace: str = "default") -> bool:
        """Create a Kubernetes deployment"""
        try:
            # Container spec
            container = client.V1Container(
                name=name,
                image=image,
                ports=[client.V1ContainerPort(container_port=p['port']) for p in ports] if ports else None,
                env=[client.V1EnvVar(name=k, value=v) for k, v in (env_vars or {}).items()]
            )

            # Pod template
            template = client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app": name}),
                spec=client.V1PodSpec(containers=[container])
            )

            # Deployment spec
            spec = client.V1DeploymentSpec(
                replicas=replicas,
                selector=client.V1LabelSelector(match_labels={"app": name}),
                template=template
            )

            # Deployment
            deployment = client.V1Deployment(
                api_version="apps/v1",
                kind="Deployment",
                metadata=client.V1ObjectMeta(name=name),
                spec=spec
            )

            self.apps_v1.create_namespaced_deployment(namespace=namespace, body=deployment)
            logger.info(f"Created deployment: {name}")
            return True
        except Exception as e:
            logger.error(f"Failed to create deployment: {e}")
            return False

    def create_service(self, name: str, ports: List[Dict], service_type: str = "ClusterIP",
                      namespace: str = "default") -> bool:
        """Create a Kubernetes service"""
        try:
            service_ports = []
            for port in ports:
                service_ports.append(client.V1ServicePort(
                    port=port['port'],
                    target_port=port['target_port'],
                    protocol=port.get('protocol', 'TCP')
                ))

            service = client.V1Service(
                api_version="v1",
                kind="Service",
                metadata=client.V1ObjectMeta(name=name),
                spec=client.V1ServiceSpec(
                    selector={"app": name},
                    ports=service_ports,
                    type=service_type
                )
            )

            self.core_v1.create_namespaced_service(namespace=namespace, body=service)
            logger.info(f"Created service: {name}")
            return True
        except Exception as e:
            logger.error(f"Failed to create service: {e}")
            return False

    def scale_deployment(self, name: str, replicas: int, namespace: str = "default") -> bool:
        """Scale a deployment"""
        try:
            self.apps_v1.patch_namespaced_deployment_scale(
                name=name,
                namespace=namespace,
                body=client.V1Scale(spec=client.V1ScaleSpec(replicas=replicas))
            )
            logger.info(f"Scaled deployment {name} to {replicas} replicas")
            return True
        except Exception as e:
            logger.error(f"Failed to scale deployment: {e}")
            return False

    def get_deployment_status(self, name: str, namespace: str = "default") -> Optional[Dict]:
        """Get deployment status"""
        try:
            deployment = self.apps_v1.read_namespaced_deployment(name=name, namespace=namespace)
            return {
                'replicas': deployment.spec.replicas,
                'ready_replicas': deployment.status.ready_replicas or 0,
                'available_replicas': deployment.status.available_replicas or 0,
                'unavailable_replicas': deployment.status.unavailable_replicas or 0
            }
        except Exception as e:
            logger.error(f"Failed to get deployment status: {e}")
            return None

    def create_ingress(self, name: str, host: str, paths: List[Dict],
                      namespace: str = "default") -> bool:
        """Create an ingress for external access"""
        try:
            ingress_paths = []
            for path in paths:
                ingress_paths.append(client.V1HTTPIngressPath(
                    path=path['path'],
                    path_type=path.get('path_type', 'Prefix'),
                    backend=client.V1IngressBackend(
                        service=client.V1IngressServiceBackend(
                            name=path['service'],
                            port=client.V1ServiceBackendPort(number=path['port'])
                        )
                    )
                ))

            ingress = client.V1Ingress(
                api_version="networking.k8s.io/v1",
                kind="Ingress",
                metadata=client.V1ObjectMeta(name=name),
                spec=client.V1IngressSpec(
                    rules=[client.V1IngressRule(
                        host=host,
                        http=client.V1HTTPIngressRuleValue(paths=ingress_paths)
                    )]
                )
            )

            self.networking_v1.create_namespaced_ingress(namespace=namespace, body=ingress)
            logger.info(f"Created ingress: {name}")
            return True
        except Exception as e:
            logger.error(f"Failed to create ingress: {e}")
            return False


class AWSManager:
    """AWS cloud management"""

    def __init__(self, region: str = "us-east-1"):
        self.region = region
        self.ec2 = boto3.client('ec2', region_name=region)
        self.ecs = boto3.client('ecs', region_name=region)
        self.elb = boto3.client('elbv2', region_name=region)
        self.cloudwatch = boto3.client('cloudwatch', region_name=region)

    def create_ec2_instance(self, ami_id: str, instance_type: str,
                          key_name: str, security_groups: List[str] = None,
                          user_data: str = None) -> Optional[str]:
        """Create EC2 instance"""
        try:
            response = self.ec2.run_instances(
                ImageId=ami_id,
                MinCount=1,
                MaxCount=1,
                InstanceType=instance_type,
                KeyName=key_name,
                SecurityGroupIds=security_groups or [],
                UserData=user_data
            )
            instance_id = response['Instances'][0]['InstanceId']
            logger.info(f"Created EC2 instance: {instance_id}")
            return instance_id
        except Exception as e:
            logger.error(f"Failed to create EC2 instance: {e}")
            return None

    def create_ecs_cluster(self, cluster_name: str) -> bool:
        """Create ECS cluster"""
        try:
            self.ecs.create_cluster(clusterName=cluster_name)
            logger.info(f"Created ECS cluster: {cluster_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to create ECS cluster: {e}")
            return False

    def deploy_to_ecs(self, cluster_name: str, service_name: str,
                     task_definition: Dict, desired_count: int = 1) -> bool:
        """Deploy service to ECS"""
        try:
            # Register task definition
            self.ecs.register_task_definition(**task_definition)

            # Create or update service
            self.ecs.create_service(
                cluster=cluster_name,
                serviceName=service_name,
                taskDefinition=task_definition['family'],
                desiredCount=desired_count
            )
            logger.info(f"Deployed service {service_name} to ECS cluster {cluster_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to deploy to ECS: {e}")
            return False

    def get_cloudwatch_metrics(self, namespace: str, metric_name: str,
                             dimensions: List[Dict] = None, start_time: datetime = None,
                             end_time: datetime = None) -> Optional[List]:
        """Get CloudWatch metrics"""
        try:
            if not start_time:
                start_time = datetime.now() - timedelta(hours=1)
            if not end_time:
                end_time = datetime.now()

            response = self.cloudwatch.get_metric_statistics(
                Namespace=namespace,
                MetricName=metric_name,
                Dimensions=dimensions or [],
                StartTime=start_time,
                EndTime=end_time,
                Period=300,  # 5 minutes
                Statistics=['Average', 'Maximum', 'Minimum']
            )
            return response['Datapoints']
        except Exception as e:
            logger.error(f"Failed to get CloudWatch metrics: {e}")
            return None


class AutoScaler:
    """Auto-scaling manager"""

    def __init__(self, k8s_manager: KubernetesManager = None, aws_manager: AWSManager = None):
        self.k8s_manager = k8s_manager
        self.aws_manager = aws_manager
        self.scaling_rules = {}
        self.monitoring_thread = None
        self.running = False

    def add_scaling_rule(self, service_name: str, metric: str, threshold: float,
                        min_replicas: int = 1, max_replicas: int = 10,
                        scale_up_factor: float = 1.5, scale_down_factor: float = 0.7):
        """Add auto-scaling rule"""
        self.scaling_rules[service_name] = {
            'metric': metric,
            'threshold': threshold,
            'min_replicas': min_replicas,
            'max_replicas': max_replicas,
            'scale_up_factor': scale_up_factor,
            'scale_down_factor': scale_down_factor,
            'current_replicas': min_replicas
        }

    def get_system_metrics(self) -> Dict[str, float]:
        """Get current system metrics"""
        return {
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_percent': psutil.virtual_memory().percent,
            'disk_usage': psutil.disk_usage('/').percent,
            'network_connections': len(psutil.net_connections())
        }

    def get_service_metrics(self, service_name: str) -> Optional[Dict[str, float]]:
        """Get service-specific metrics"""
        try:
            # This would integrate with actual monitoring systems
            # For now, return mock data
            return {
                'response_time': 0.1,  # seconds
                'error_rate': 0.01,    # percentage
                'throughput': 100      # requests per second
            }
        except Exception as e:
            logger.error(f"Failed to get service metrics: {e}")
            return None

    def scale_service(self, service_name: str, new_replicas: int) -> bool:
        """Scale a service to new replica count"""
        if not self.k8s_manager:
            logger.error("Kubernetes manager not available for scaling")
            return False

        rule = self.scaling_rules.get(service_name)
        if not rule:
            return False

        # Clamp to min/max
        new_replicas = max(rule['min_replicas'], min(rule['max_replicas'], new_replicas))

        success = self.k8s_manager.scale_deployment(service_name, new_replicas)
        if success:
            rule['current_replicas'] = new_replicas
            logger.info(f"Scaled {service_name} to {new_replicas} replicas")

        return success

    def check_scaling_rules(self):
        """Check all scaling rules and apply scaling if needed"""
        for service_name, rule in self.scaling_rules.items():
            try:
                # Get current metrics
                if rule['metric'] == 'cpu':
                    metrics = self.get_system_metrics()
                    current_value = metrics.get('cpu_percent', 0)
                elif rule['metric'] == 'memory':
                    metrics = self.get_system_metrics()
                    current_value = metrics.get('memory_percent', 0)
                else:
                    service_metrics = self.get_service_metrics(service_name)
                    current_value = service_metrics.get(rule['metric'], 0) if service_metrics else 0

                # Check scaling conditions
                current_replicas = rule['current_replicas']

                if current_value > rule['threshold'] and current_replicas < rule['max_replicas']:
                    # Scale up
                    new_replicas = int(current_replicas * rule['scale_up_factor'])
                    self.scale_service(service_name, new_replicas)

                elif current_value < rule['threshold'] * 0.7 and current_replicas > rule['min_replicas']:
                    # Scale down
                    new_replicas = int(current_replicas * rule['scale_down_factor'])
                    self.scale_service(service_name, new_replicas)

            except Exception as e:
                logger.error(f"Error checking scaling rule for {service_name}: {e}")

    def start_auto_scaling(self, check_interval: int = 60):
        """Start auto-scaling monitoring"""
        if self.running:
            return

        self.running = True

        def monitoring_loop():
            while self.running:
                try:
                    self.check_scaling_rules()
                except Exception as e:
                    logger.error(f"Auto-scaling error: {e}")
                time.sleep(check_interval)

        self.monitoring_thread = threading.Thread(target=monitoring_loop, daemon=True)
        self.monitoring_thread.start()
        logger.info("Auto-scaling monitoring started")

    def stop_auto_scaling(self):
        """Stop auto-scaling monitoring"""
        self.running = False
        if self.monitoring_thread:
            self.monitoring_thread.join()
        logger.info("Auto-scaling monitoring stopped")


class DeploymentManager:
    """Main deployment manager coordinating all deployment activities"""

    def __init__(self):
        self.docker_manager = DockerManager()
        self.k8s_manager = None
        self.aws_manager = None
        self.auto_scaler = None

    def initialize_kubernetes(self, config_file: str = None):
        """Initialize Kubernetes manager"""
        try:
            self.k8s_manager = KubernetesManager(config_file)
            self.auto_scaler = AutoScaler(self.k8s_manager, self.aws_manager)
            return True
        except Exception as e:
            logger.error(f"Failed to initialize Kubernetes: {e}")
            return False

    def initialize_aws(self, region: str = "us-east-1"):
        """Initialize AWS manager"""
        try:
            self.aws_manager = AWSManager(region)
            if self.auto_scaler:
                self.auto_scaler.aws_manager = self.aws_manager
            return True
        except Exception as e:
            logger.error(f"Failed to initialize AWS: {e}")
            return False

    def deploy_to_docker(self, config: Dict) -> bool:
        """Deploy using Docker"""
        try:
            # Build image
            if not self.docker_manager.build_image(
                config['dockerfile_path'],
                config['image_name'],
                config.get('tag', 'latest')
            ):
                return False

            # Push to registry if specified
            if config.get('registry'):
                if not self.docker_manager.push_image(
                    config['image_name'],
                    config.get('tag', 'latest'),
                    config['registry']
                ):
                    return False

            # Run container
            container_id = self.docker_manager.run_container(
                f"{config.get('registry', '')}/{config['image_name']}:{config.get('tag', 'latest')}",
                config['container_name'],
                config.get('ports'),
                config.get('environment'),
                config.get('volumes')
            )

            return container_id is not None
        except Exception as e:
            logger.error(f"Docker deployment failed: {e}")
            return False

    def deploy_to_kubernetes(self, config: Dict) -> bool:
        """Deploy to Kubernetes"""
        if not self.k8s_manager:
            logger.error("Kubernetes not initialized")
            return False

        try:
            # Create deployment
            if not self.k8s_manager.create_deployment(
                config['name'],
                config['image'],
                config.get('replicas', 1),
                config.get('ports'),
                config.get('env_vars'),
                config.get('namespace', 'default')
            ):
                return False

            # Create service
            if config.get('service'):
                if not self.k8s_manager.create_service(
                    config['name'],
                    config['ports'],
                    config.get('service_type', 'ClusterIP'),
                    config.get('namespace', 'default')
                ):
                    return False

            # Create ingress
            if config.get('ingress'):
                if not self.k8s_manager.create_ingress(
                    config['name'],
                    config['ingress']['host'],
                    config['ingress']['paths'],
                    config.get('namespace', 'default')
                ):
                    return False

            return True
        except Exception as e:
            logger.error(f"Kubernetes deployment failed: {e}")
            return False

    def deploy_to_aws(self, config: Dict) -> bool:
        """Deploy to AWS"""
        if not self.aws_manager:
            logger.error("AWS not initialized")
            return False

        try:
            if config.get('ecs'):
                # ECS deployment
                return self.aws_manager.deploy_to_ecs(
                    config['ecs']['cluster_name'],
                    config['ecs']['service_name'],
                    config['ecs']['task_definition'],
                    config['ecs'].get('desired_count', 1)
                )
            elif config.get('ec2'):
                # EC2 deployment
                instance_id = self.aws_manager.create_ec2_instance(
                    config['ec2']['ami_id'],
                    config['ec2']['instance_type'],
                    config['ec2']['key_name'],
                    config['ec2'].get('security_groups'),
                    config['ec2'].get('user_data')
                )
                return instance_id is not None
            else:
                logger.error("No valid AWS deployment configuration")
                return False
        except Exception as e:
            logger.error(f"AWS deployment failed: {e}")
            return False

    def setup_auto_scaling(self, scaling_config: Dict):
        """Setup auto-scaling rules"""
        if not self.auto_scaler:
            logger.error("Auto-scaler not initialized")
            return False

        try:
            for rule in scaling_config.get('rules', []):
                self.auto_scaler.add_scaling_rule(**rule)

            if scaling_config.get('enabled', False):
                self.auto_scaler.start_auto_scaling(
                    scaling_config.get('check_interval', 60)
                )

            return True
        except Exception as e:
            logger.error(f"Failed to setup auto-scaling: {e}")
            return False

    def create_deployment_config(self, deployment_type: str, **kwargs) -> Dict:
        """Create deployment configuration template"""
        if deployment_type == 'docker':
            return {
                'dockerfile_path': kwargs.get('dockerfile_path', '.'),
                'image_name': kwargs.get('image_name', 'stock-prediction-app'),
                'tag': kwargs.get('tag', 'latest'),
                'registry': kwargs.get('registry'),
                'container_name': kwargs.get('container_name', 'stock-prediction-container'),
                'ports': kwargs.get('ports', {'5000/tcp': 5000}),
                'environment': kwargs.get('environment', {}),
                'volumes': kwargs.get('volumes', {})
            }
        elif deployment_type == 'kubernetes':
            return {
                'name': kwargs.get('name', 'stock-prediction'),
                'image': kwargs.get('image', 'stock-prediction-app:latest'),
                'replicas': kwargs.get('replicas', 3),
                'namespace': kwargs.get('namespace', 'default'),
                'ports': kwargs.get('ports', [{'port': 5000}]),
                'env_vars': kwargs.get('env_vars', {}),
                'service': kwargs.get('service', True),
                'service_type': kwargs.get('service_type', 'ClusterIP'),
                'ingress': kwargs.get('ingress')
            }
        elif deployment_type == 'aws':
            return {
                'ecs': {
                    'cluster_name': kwargs.get('cluster_name', 'stock-prediction-cluster'),
                    'service_name': kwargs.get('service_name', 'stock-prediction-service'),
                    'task_definition': kwargs.get('task_definition', {}),
                    'desired_count': kwargs.get('desired_count', 1)
                }
            }
        else:
            raise ValueError(f"Unknown deployment type: {deployment_type}")


# Flask monitoring API
def create_monitoring_api(deployment_manager: DeploymentManager) -> Flask:
    """Create monitoring API"""
    app = Flask(__name__)

    @app.route('/health')
    def health_check():
        """Health check endpoint"""
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'services': {
                'docker': deployment_manager.docker_manager is not None,
                'kubernetes': deployment_manager.k8s_manager is not None,
                'aws': deployment_manager.aws_manager is not None,
                'auto_scaler': deployment_manager.auto_scaler is not None
            }
        })

    @app.route('/metrics')
    def get_metrics():
        """Get system metrics"""
        if deployment_manager.auto_scaler:
            system_metrics = deployment_manager.auto_scaler.get_system_metrics()
            return jsonify({
                'system': system_metrics,
                'timestamp': datetime.now().isoformat()
            })
        return jsonify({'error': 'Auto-scaler not initialized'}), 500

    @app.route('/deploy', methods=['POST'])
    def deploy():
        """Deploy application"""
        data = request.get_json()

        deployment_type = data.get('type')
        config = data.get('config', {})

        if deployment_type == 'docker':
            success = deployment_manager.deploy_to_docker(config)
        elif deployment_type == 'kubernetes':
            success = deployment_manager.deploy_to_kubernetes(config)
        elif deployment_type == 'aws':
            success = deployment_manager.deploy_to_aws(config)
        else:
            return jsonify({'error': 'Invalid deployment type'}), 400

        if success:
            return jsonify({'status': 'deployment_started'})
        else:
            return jsonify({'error': 'deployment_failed'}), 500

    @app.route('/scale/<service_name>', methods=['POST'])
    def scale_service(service_name):
        """Scale a service"""
        data = request.get_json()
        replicas = data.get('replicas')

        if not replicas:
            return jsonify({'error': 'replicas not specified'}), 400

        if deployment_manager.auto_scaler:
            success = deployment_manager.auto_scaler.scale_service(service_name, replicas)
            if success:
                return jsonify({'status': 'scaled', 'replicas': replicas})
            else:
                return jsonify({'error': 'scaling_failed'}), 500
        else:
            return jsonify({'error': 'auto-scaler not initialized'}), 500

    return app


if __name__ == "__main__":
    # Example usage
    deployment_manager = DeploymentManager()

    # Initialize managers
    deployment_manager.initialize_kubernetes()
    deployment_manager.initialize_aws()

    # Create deployment config
    docker_config = deployment_manager.create_deployment_config(
        'docker',
        image_name='stock-prediction-app',
        container_name='stock-prediction-container',
        ports={'5000/tcp': 5000},
        environment={'FLASK_ENV': 'production'}
    )

    # Deploy to Docker
    success = deployment_manager.deploy_to_docker(docker_config)
    print(f"Docker deployment: {'Success' if success else 'Failed'}")

    # Setup auto-scaling
    scaling_config = {
        'enabled': True,
        'check_interval': 60,
        'rules': [{
            'service_name': 'stock-prediction',
            'metric': 'cpu',
            'threshold': 70.0,
            'min_replicas': 1,
            'max_replicas': 5,
            'scale_up_factor': 1.5,
            'scale_down_factor': 0.7
        }]
    }

    deployment_manager.setup_auto_scaling(scaling_config)

    # Start monitoring API
    monitoring_app = create_monitoring_api(deployment_manager)
    monitoring_app.run(host='0.0.0.0', port=8000, debug=False)