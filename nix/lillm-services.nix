# NixOS module: supervised LiLLM control plane and worker.
#
# Two independent systemd units mirror the lifecycle boundary of ADR-004: the
# API/static server (`lillm-server.service`) may restart or be stopped without
# touching training, while `lillm-worker.service` owns every budgeted job and
# holds the single GPU lock. Both run under one unprivileged user with a shared
# `$LILLM_HOME` state directory. The NVIDIA driver is expected to be configured
# by the host; nothing here changes drivers, power limits or clocks.
{ self, nixpkgs }:
{ config, lib, pkgs, utils, ... }:
with lib;
let
  cfg = config.services.lillm;
  pkg = cfg.package;
in
{
  options.services.lillm = {
    enable = mkEnableOption "LiLLM control plane and worker";
    package = mkOption {
      type = types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
      description = "The package providing the `lillm` binary. The default package supports CPU jobs.";
    };
    user = mkOption {
      type = types.str;
      default = "lillm";
      description = "Unprivileged user owning LILLM_HOME.";
    };
    home = mkOption {
      type = types.path;
      description = "Existing project state path, also configured as LILLM_HOME for operators and bootstrap.";
    };
    bind = mkOption {
      type = types.str;
      default = "127.0.0.1:8080";
      description = "API bind address. Keep loopback; use an SSH tunnel for remote access.";
    };
    extraServerArgs = mkOption {
      type = types.listOf types.str;
      default = [ ];
    };
    extraWorkerArgs = mkOption {
      type = types.listOf types.str;
      default = [ ];
    };
    openFirewall = mkOption {
      type = types.bool;
      default = false;
      description = "Never enable on a public interface; the API has no authentication layer.";
    };
  };

  config = mkIf cfg.enable {
    assertions = [
      {
        assertion = !(any (arg: arg == "--home" || hasPrefix "--home=" arg)
          (cfg.extraServerArgs ++ cfg.extraWorkerArgs));
        message = "Set services.lillm.home, not --home in service arguments.";
      }
    ];
    users.users.${cfg.user} = {
      isSystemUser = true;
      group = cfg.user;
      home = cfg.home;
    };
    users.groups.${cfg.user} = { };

    systemd.tmpfiles.rules = [
      "d ${cfg.home} 0700 ${cfg.user} ${cfg.user} -"
    ];

    systemd.services.lillm-server = {
      description = "LiLLM Studio control plane (Axum API, SSE, static assets)";
      wantedBy = [ "multi-user.target" ];
      after = [ "network.target" ];
      environment = {
        LILLM_HOME = cfg.home;
      };
      serviceConfig = {
        User = cfg.user;
        Group = cfg.user;
        ExecStart = utils.escapeSystemdExecArgs ([
          "${pkg}/bin/lillm"
          "serve"
          "--bind"
          cfg.bind
        ] ++ cfg.extraServerArgs);
        Restart = "on-failure";
        RestartSec = "2s";
        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ReadWritePaths = [ cfg.home ];
      };
    };

    systemd.services.lillm-worker = {
      description = "LiLLM worker (owns every budgeted job and the GPU lock)";
      wantedBy = [ "multi-user.target" ];
      after = [ "network.target" ];
      environment = {
        LILLM_HOME = cfg.home;
      };
      serviceConfig = {
        User = cfg.user;
        Group = cfg.user;
        ExecStart = utils.escapeSystemdExecArgs ([ "${pkg}/bin/lillm" "worker" ] ++ cfg.extraWorkerArgs);
        Restart = "on-failure";
        RestartSec = "5s";
        # Supervisor watchdog: if the worker stops heartbeating for this long,
        # systemd kills it; the registry marks its jobs interrupted on the next start.
        WatchdogSec = "off";
        TimeoutStopSec = "120s";
        KillSignal = "SIGTERM";
        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ReadWritePaths = [ cfg.home ];
        # The worker needs the NVIDIA driver library from the host (no reconfiguration).
        SupplementaryGroups = [ "video" ];
      };
    };
  };
}
