"""Analyse and plot space weather datasets."""

import copy
import decimal
import gzip
import importlib
import importlib.metadata
import logging
import netrc
import os
import re
import shutil
import time
import traceback
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlparse, urlunparse
from urllib.request import urlopen

import numpy as np

import auroraplot.dt64tools as dt64
from auroraplot.tools import smart_open

__package__ = "auroraplot"
__license__ = "MIT"
__author__ = "Steve Marple"

try:
    # Obtain the version from the package manager; this is unlikely to work in a development environment.
    __version__ = importlib.metadata.version(__package__)
except importlib.metadata.PackageNotFoundError:
    # Obtain the version number from the file that should be shipped with the package. This may not work in a
    # development environment because the file is created on-the-fly when generating sdist and wheel packages.
    version_file = Path(__file__).with_name("_version.py")
    if version_file.exists():
        _ = version_file.read_text().strip()
        m_version = re.search(r"^\s*__version__\s*=\s*[\'\"](.+?)[\'\"]", _)
        if m_version:
            __version__ = m_version.group(1)
        else:
            __version__ = _


logger = logging.getLogger(__name__)

# Don't warn about NaNs
np.seterr(invalid="ignore")

plot_datetime_units = os.getenv("AURORAPLOT_PLOT_DATETIME_UNITS")
plot_datetime_epoch = os.getenv("AURORAPLOT_PLOT_DATETIME_EPOCH")
plot_timedelta_units = os.getenv("AURORAPLOT_PLOT_TIMEDELTA_UNITS")
plot_timedelta_epoch = os.getenv("AURORAPLOT_PLOT_TIMEDELTA_EPOCH")

epoch64_us = np.datetime64("1970-01-01T00:00:00", "us")

projects = {}

colors = ["b", "g", "r"]


# def safe_eval(s):
#     """Like eval but without allowing the user to access builtin
#     functions or locals."""
#     return eval(s, {'__builtins__': None}, {})


# class Instrument(object):
#

# def copy_dict(d, *keys):
#     """Make a copy of only the `keys` from dictionary `d`."""
#     return {key: d[key] for key in keys}


def set_timezone(timezone: str = "UTC") -> None:
    if "TZ" not in os.environ or os.environ["TZ"] != timezone:
        # Try to force all times to be read as UTC
        try:
            os.environ["TZ"] = timezone
            time.tzset()
        except Exception as e:
            logger.error(e)


def add_project(project_name, project_info) -> None:
    """
    Helper function for datasets to register project and site
    information. To allow local customisation of file location a call
    to the "add_project_hook" function in the auroraplot_custom module
    is loaded. This function, if it exists, should modify the
    registered site information to suit local policy.
    """

    if project_name in projects:
        projects[project_name].update(project_info)
    else:
        projects[project_name] = project_info

    if hasattr(auroraplot_custom, "add_project_hook"):
        auroraplot_custom.add_project_hook(project_name=project_name)


def str_units_parts(
    val: float | decimal.Decimal,
    unit: str | None,
    prefix: str | None = None,
    sep: str | None = None,
    degrees_dir: tuple[str, str] | None = None,
    fmt: str = "%(adj)g%(sep)s%(prefix)s%(unit)s%(dir)s",
    want_ascii: bool = True,
) -> dict[str, Any]:
    """Return a string formatted with its units
    val: data value
    unit: SI or other unit
    prefix: standard prefix to use with unit, or None for automatic selection
    sep: separator, ' ' unless units are degrees when it is empty
    degrees_dir: direction indicator for degrees, length 2 iterable eg, ['N', 'S']
    fmt: format specifier
    want_ascii: if true use u as prefix for micro
    """

    is_degrees = unit in ("deg", "degrees", "\N{DEGREE SIGN}", "°")
    prefixes = {
        "y": -24,  # yocto
        "z": -21,  # zepto
        "a": -18,  # atto
        "f": -15,  # femto
        "p": -12,  # pico
        "n": -9,  # nano
        "µ": -6,  # micro
        "u": -6,  # micro
        "m": -3,  # milli
        "c": -2,  # centi
        "d": -1,  # deci
        "": 0,
        "da": 1,  # deca
        "h": 2,  # hecto
        "k": 3,  # kilo
        "M": 6,  # mega
        "G": 9,  # giga
        "T": 12,  # tera
        "P": 15,  # peta
        "E": 18,  # exa
        "Z": 21,  # zetta
        "Y": 24,  # yotta
    }

    val = float(val)
    if unit is None:
        unit = ""
    if is_degrees:
        if sep is None:
            sep = ""
        if prefix is None:
            prefix = ""  # Do not calculate automatically
    elif unit == "\N{DEGREE SIGN}C":
        # Don't calculate prefixes with degrees C
        if sep is None:
            sep = " "
        if prefix is None:
            prefix = ""  # Do not calculate automatically
    elif sep is None:
        sep = " "

    if prefix is None:
        if unit in ("", "%"):
            log_mul = 0
        elif np.isfinite(val) and val != 0:
            log10_val = np.log10(abs(val))
            log_mul = int(np.floor(np.abs(np.spacing(log10_val)) + log10_val / 3.0) * 3)
        else:
            log_mul = 1

        # Find matching prefix
        for k in prefixes:
            if prefixes[k] == log_mul:
                prefix = k
                break
        assert prefix is not None, "prefix should not be None"
        multiplier = 10**log_mul
    else:
        multiplier = 10 ** prefixes[prefix]

    if want_ascii and 9e-07 <= multiplier < 11e-7:
        prefix = "u"

    adj = val if multiplier == 1 else val / multiplier

    if is_degrees and degrees_dir is not None:
        # include N/S or other direction indicator
        if val >= 0:
            direction = degrees_dir[0]
        else:
            direction = degrees_dir[1]
            adj = -adj
    else:
        direction = ""

    if prefix is None:
        prefix = ""

    d = {
        "sep": sep,
        "prefix": prefix,
        "unit": unit,
        "val": val,
        "mul": multiplier,
        "dir": direction,
        "adj": adj,
        "fmt": fmt,
        "fmtunit": prefix,
    }
    if unit:
        d["fmtunit"] = f"{d['fmtunit']}{unit}"

    d["str"] = fmt % d
    return d


def str_units(
    val: float | decimal.Decimal,
    unit: str | None,
    prefix: str | None = None,
    sep: str | None = None,
    degrees_dir: tuple[str, str] | None = None,
    fmt: str = "%(adj)g%(sep)s%(prefix)s%(unit)s%(dir)s",
    want_ascii: bool = True,
) -> str:
    """Return a string formatted with its units
    val: data value
    unit: SI or other unit
    prefix: standard prefix to use with unit, or None for automatic selection
    sep: separator, ' ' unless units are degrees when it is empty
    degrees_dir: direction indicator for degrees, length 2 iterable eg, ['N', 'S']
    fmt: format specifier
    want_ascii: if true use u as prefix for micro
    """
    return str_units_parts(val, unit, prefix, sep, degrees_dir, fmt, want_ascii)["str"]


def format_project_site(project, site):
    return project + " / " + site


def get_projects():
    """Return list of known projects.

    Only projects imported at the time are listed.  The project key
    must match its abbreviation, any aliased entries are ignored."""
    r = []
    for p in projects:
        if projects[p]["abbreviation"] == p:
            r.append(p)
    return r


def get_project_info(project, info=None):
    if project not in projects:
        raise KeyError("Unknown project (%s)" % project)
    if info is None:
        return projects[project]
    elif info not in projects[project]:
        raise KeyError("Unknown info (%s)" % info)
    else:
        return projects[project][info]


def get_sites(project):
    if project not in projects:
        raise KeyError("Unknown project (%s)" % project)
    return projects[project]["sites"].keys()


def has_site_info(project, site, info) -> bool:
    # Sanity checking
    if project not in projects:
        raise KeyError("Unknown project (%s)" % project)
    elif site not in projects[project]["sites"]:
        raise KeyError("Unknown site (%s)" % site)
    return info in projects[project]["sites"][site]


def get_site_info(project: str, site: str, info: str | None = None):
    # Sanity checking
    if project not in projects:
        raise KeyError("Unknown project (%s)" % project)
    elif site not in projects[project]["sites"]:
        raise KeyError("Unknown site (%s)" % site)
    if info is None:
        return projects[project]["sites"][site]
    elif info not in projects[project]["sites"][site]:
        raise KeyError("Unknown info (%s)" % info)
    else:
        return projects[project]["sites"][site][info]


def get_site_start_time(project: str, site: str) -> np.datetime64 | None:
    return get_site_info(project, site, "start_time")


def get_site_end_time(project: str, site: str) -> np.datetime64 | None:
    return get_site_info(project, site, "end_time")


def get_data_types(project, site):
    """
    Returns a list of data_types for a particular project and site.
    """
    return list(get_site_info(project, site)["data_types"].keys())


def get_archives(project, site, data_type):
    """
    Get archive names associated with a particular project, site, and data_type.

    Returns tuple containing a list of archive names, and a string
    naming the default archive.
    """

    site_info = get_site_info(project, site)
    if data_type not in site_info["data_types"]:
        raise KeyError("Unknown data_type (%s)" % data_type)

    archive_names = []
    default_name = ""
    archives = site_info["data_types"][data_type]
    for akey in list(archives.keys()):
        if isinstance(archives[akey], dict):
            archive_names.append(akey)
        elif isinstance(archives[akey], str):
            default_name = archives[akey]
    return archive_names, default_name


def get_archive_info(project, site, data_type, archive=None):
    """
    Get relevant details about a data archive

    project: name of the project (upper case)

    site: site abbreviation (upper case)

    data_type: class name of the data type to be loaded

    The following optional parameters are recognised:

    archive: name of the archive. Required if more than one archive is
        present and there is not an archive called "default".


    Returns:
        A tuple containing the archive name and a dictionary of
        archive details. This includes the following keys:

        channels: numpy array of channel names (or possibly numbers)

        path: strftime format path or URL to load/save data

        converter: function reference for converting a file into a
            single object of type data_type. Used by load_data(). Not
            required if load_function is included.

        load_function: function reference used to load data. If not
            None then load_data() hands over the entire data loading
            process to this function.

        nominal_cadence: numpy.timedelta64 interval indicating maximum
            normal interval between samples. Used to mark missing data
            when plotting.

        format: name of the data file format (optional).
    """
    # Sanity checking
    if project not in projects:
        raise ValueError(f"Unknown project ({project})")
    elif site not in projects[project]["sites"]:
        raise ValueError(f"Unknown site ({site})")
    site_info = get_site_info(project, site)
    if data_type not in site_info["data_types"]:
        raise ValueError(f"Unknown data_type ({data_type})")

    if archive is None or archive == "default":
        if len(site_info["data_types"][data_type]) == 1:
            # Only one archive, so default is implicit
            archive = list(site_info["data_types"][data_type].keys())[0]
        elif "default" in site_info["data_types"][data_type]:
            # Use explicit default
            if isinstance(site_info["data_types"][data_type]["default"], str):
                archive = site_info["data_types"][data_type]["default"]
            else:
                archive = "default"
        else:
            raise TypeError("archive must be specified (multiple choices and no default)")

    if archive not in site_info["data_types"][data_type]:
        raise ValueError(f"Unknown archive ({archive}) for {format_project_site(project, site)}")

    # archive data
    return archive, site_info["data_types"][data_type][archive]


def is_operational(
    project: str,
    site: str,
    t1: np.datetime64 | None = None,
    t2: np.datetime64 | None = None,
    now: np.datetime64 | None = None,
) -> bool:
    if now is None:
        now = np.datetime64("now")
    if t1 is None and t2 is None:
        t1 = now

    st = get_site_start_time(project, site)
    et = get_site_end_time(project, site)
    if st is None:
        st = np.datetime64("0001-01-01")
    if et is None:
        et = now + np.timedelta64(1, "h")

    if t1 is not None and st <= t1 < et:
        return True
    if t2 is not None and st < t2 <= et:
        return True
    if t1 is not None and t2 is not None and t1 <= st and t2 >= et:
        return True
    return False


def load_data(
    project,
    site,
    data_type,
    start_time,
    end_time,
    archive=None,
    channels=None,
    path=None,
    load_function=None,
    raise_all: bool = False,
    cadence=None,
    aggregate=None,
    filter_function=None,
    use_cache=None,
    now=None,
):
    """Load data.
    project: name of the project (upper case)

    site: site abbreviation (upper case)

    data_type: class name of the data type to be loaded

    start_time: start time (inclusive) of the data set

    end_time: end time (exclusive) of the data set

    The following optional parameters are recognised:

    archive: name of the archive. Required if more than one archive is
        present and there is not an archive called "default".

    channels: data channel(s) to load. All are loaded if not specified

    path: URL or file path, specified as a strftime format specifier.
        Alternatively can be a function reference which is passed the
        time and returns the filename. If given this overrides the
        standard load path.

    load_function: Pass responsibility for loading the data to the given
        function reference, after validating the input parameters.

    """
    archive, ad = get_archive_info(project, site, data_type, archive=archive)
    cad_units = dt64.get_units(ad["nominal_cadence"])
    start_time = start_time.astype(f"datetime64[{cad_units}]")
    end_time = end_time.astype(f"datetime64[{cad_units}]")

    if channels is None:
        channels = ad["channels"]
    else:
        # Could be as single channel name or a list of channels
        if isinstance(channels, str):
            if channels not in ad["channels"]:
                raise ValueError(f"Unknown channel {channels}")
            channels = [channels]
        else:
            for c in channels:
                if c not in ad["channels"]:
                    raise ValueError(f"Unknown channel {c}")

    if path is None:
        path = ad["path"]

    if load_function is None:
        load_function = ad.get("load_function")

    if filter_function is None:
        filter_function = ad.get("filter_function")

    if load_function:
        # Pass responsibility for loading to some other
        # function. Parameters have already been checked.
        return load_function(
            project,
            site,
            data_type,
            start_time,
            end_time,
            archive=archive,
            channels=channels,
            path=path,
            raise_all=raise_all,
            cadence=cadence,
            aggregate=aggregate,
            filter_function=filter_function,
        )

    data = []
    for t in dt64.dt64_range(dt64.floor(start_time, ad["duration"]), end_time, ad["duration"]):
        # A local copy of the file to be loaded, possibly an
        # uncompressed version.
        temp_file_name = None

        t2 = t + ad["duration"]
        if hasattr(path, "__call__"):
            # Function: call it with relevant information to get the path
            file_name = path(
                t,
                project=project,
                site=site,
                data_type=data_type,
                archive=archive,
                channels=channels,
            )
        else:
            # Expand path with project, site, data_type, archive, and channels before passing to strftime(). Accept
            # lower-cased versions too.
            file_name = dt64.strftime(
                t,
                path.format(
                    project=project,
                    project_lc=project.lower(),
                    site=site,
                    site_lc=site.lower(),
                    data_type=data_type,
                    data_type_lc=data_type.lower(),
                    archive=archive,
                    archive_lc=archive.lower(),
                    channels=channels,
                    channels_lc=[c.lower() for c in channels],
                ),
            )
            assert isinstance(file_name, str)

        url_parts = urlparse(file_name)
        if url_parts.scheme in ("ftp", "http", "https"):
            if ad.get("cache_dir"):
                if now is None:
                    now = np.datetime64("now", "s")
                dtd = ad.get("data_transfer_delay", np.timedelta64(0, "s"))
                if use_cache is None:
                    if t2 + dtd < now:
                        uc = True  # OK to try fetching from the cache
                    else:
                        uc = False
                        logger.debug("data too new to cache")
                else:
                    uc = use_cache
                cache_filename = os.path.normpath(os.path.join(ad["cache_dir"], file_name.replace(":", "/")))
                logger.debug("cache file: " + cache_filename)
                if uc:
                    if os.path.exists(cache_filename):
                        file_name = cache_filename
                        logger.debug("cache hit")
                    else:
                        file_name = download_url(file_name, dest=cache_filename)
                else:
                    # Download but discard after use
                    file_name = download_url(file_name)
                    temp_file_name = file_name
            else:
                # No cache so discard after use
                file_name = download_url(file_name)
                temp_file_name = file_name

            if file_name is None:
                continue

        elif url_parts.scheme == "file":
            file_name = url_parts.path

        if not os.path.exists(file_name):
            logger.info("missing file %s", file_name)
            continue

        # Now only need to access local files
        if os.path.splitext(url_parts.path)[1] in (".gz", ".dgz"):
            # Transparently uncompress
            gunzipped_file = None
            try:
                logger.debug("unzipping %s", file_name)
                gunzipped_file = NamedTemporaryFile(prefix=__name__, delete=False)
                with gzip.open(file_name, "rb") as gzip_file:
                    shutil.copyfileobj(gzip_file, gunzipped_file)  # type: ignore[bad-argument-type]
                gunzipped_file.close()
            except KeyboardInterrupt:
                raise
            except Exception:  # type: ignore[broad-exception]
                if gunzipped_file:
                    gunzipped_file.close()
                    os.unlink(gunzipped_file.name)
                    # noinspection unused-local
                    gunzipped_file = None
                continue
            finally:
                if temp_file_name:
                    logger.debug("deleting temporary file " + temp_file_name)
                    os.unlink(temp_file_name)

            temp_file_name = gunzipped_file.name
            file_name = temp_file_name

        logger.info(f"loading {file_name}")

        try:
            tmp = ad["load_converter"](
                file_name,
                ad,
                project=project,
                site=site,
                data_type=data_type,
                start_time=t,
                end_time=t2,
                channels=channels,
                archive=archive,
                path=path,
                raise_all=raise_all,
            )
            if tmp is not None:
                if cadence is not None and cadence <= ad["duration"]:
                    tmp.set_cadence(cadence, aggregate=aggregate, inplace=True)
                data.append(tmp)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if raise_all:
                raise
            logger.info(f"Could not load {file_name}")
            logger.debug(str(e))
            logger.debug(traceback.format_exc())

        finally:
            if temp_file_name:
                logger.debug(f"deleting temporary file {temp_file_name}")
                os.unlink(temp_file_name)

    if len(data) == 0:
        return None

    r = concatenate(data, sort=False)
    r.extract(inplace=True, start_time=start_time, end_time=end_time, channels=channels)

    if cadence is not None and cadence > ad["duration"]:
        # cadence too large to apply on results of loading each file,
        # apply to combined object
        r.set_cadence(cadence, aggregate=aggregate, inplace=True)

    if filter_function:
        logger.debug("filtering with function %s", filter_function.__name__)
        r = filter_function(r)

    return r


def concatenate(objs, sort=False):
    obj_type = type(objs[0])
    project = objs[0].project
    site = objs[0].site
    channels = objs[0].channels
    start_time = []
    end_time = []
    sam_st_list = []  # sample start times
    sam_et_list = []  # sample start times
    integration_interval = []
    cadence_list = []
    data_list = []
    units = objs[0].units
    for a in objs:
        assert isinstance(a, obj_type)
        assert a.project == project
        assert a.site == site
        assert np.all(a.channels == channels)
        assert a.units == units
        start_time.append(a.start_time)
        end_time.append(a.end_time)
        sam_st_list.append(a.sample_start_time)
        sam_et_list.append(a.sample_end_time)
        if a.integration_interval is None:
            # All integration intervals must be discarded
            integration_interval = None
        elif integration_interval is not None:
            integration_interval.append(a.integration_interval)
        cadence_list.append(a.nominal_cadence)
        data_list.append(a.data)

    if integration_interval is not None:
        integration_interval = np.concatenate(dt64.match_units(integration_interval), axis=1)

    sample_start_time = np.concatenate(dt64.match_units(sam_st_list))
    sample_end_time = np.concatenate(dt64.match_units(sam_et_list))
    return obj_type(
        project=project,
        site=site,
        channels=channels,
        start_time=np.min(start_time),
        end_time=np.max(end_time),
        sample_start_time=sample_start_time,
        sample_end_time=sample_end_time,
        integration_interval=integration_interval,
        nominal_cadence=np.max(cadence_list),
        data=np.concatenate(data_list, axis=1),
        units=units,
        sort=sort,
    )


def parse_project_site_list(p_s_list, sort=False, wantdict=False):
    """Parse an array of strings to unique project/site lists"""
    project_list = []
    site_list = []
    sites_found = {}
    for p_s in p_s_list:
        m = re.match("^([a-z0-9_]+)(/([a-z0-9_]+))?$", p_s, re.IGNORECASE)
        assert m is not None, "Not in form PROJECT or PROJECT/SITE"
        p = m.groups()[0].upper()
        if p not in projects:
            try:
                logger.info("trying to import auroraplot.datasets." + p.lower())
                importlib.import_module("auroraplot.datasets." + p.lower())
            finally:
                if p not in projects:
                    raise ValueError(f"Project {p} is not known")

        if m.groups()[2] is None:
            # Given just 'PROJECT'
            sites = get_sites(p)
        else:
            sites = [m.groups()[2].upper()]

        if p not in sites_found:
            sites_found[p] = {}
        for s in sites:
            if s not in sites_found[p]:
                # Not seen this project/site before
                assert s in get_sites(p), "Site %s/%s is not known" % (p, s)
                sites_found[p][s] = True
                project_list.append(p)
                site_list.append(s)

    if wantdict:
        return sites_found
    elif sort:
        p_list = []
        s_list = []
        for p in sorted(sites_found):
            for s in sorted(sites_found[p]):
                p_list.append(p)
                s_list.append(s)
        return p_list, s_list
    else:
        return project_list, site_list


def parse_archive_selection(selection, defaults: dict | None = None):
    r = copy.deepcopy(defaults) if defaults is not None else {}
    for proj_site, arch in selection:
        p_list, s_list = parse_project_site_list([proj_site])
        for n in range(len(p_list)):
            if p_list[n] not in r:
                r[p_list[n]] = {}
            r[p_list[n]][s_list[n]] = arch
    return r


def download_url(url, prefix=__name__, temporary_file=True, dest=None):
    logger.info("downloading " + url)
    # For selected schemes attempt to insert authentication
    # data from .netrc
    url_parts = urlparse(url)
    hostname = url_parts.hostname
    if isinstance(hostname, bytes):
        hostname = hostname.decode()
    if (
        url_parts.scheme in ("ftp", "http", "https") and url_parts.netloc.find("@") == -1  # type: ignore[bad-argument-type]
    ):
        # No authentication so attempt to insert details from netrc
        auth = None
        try:
            if isinstance(hostname, str):
                n = netrc.netrc()
                auth = n.authenticators(hostname)
        except OSError:
            pass  # File probably not found
        except netrc.NetrcParseError as e:
            logger.warning(f"Ignoring netrc parse error: {e}")

        if auth and isinstance(hostname, str):
            logger.debug("inserting authentication details into URL")
            netloc = f"{auth[0]}:{auth[2]}@{hostname}"

            if url_parts.port:
                netloc = f"{netloc}:{url_parts.port}"
            url_parts2 = [url_parts[0], netloc]
            url_parts2.extend(url_parts[2:])
            url = urlunparse(url_parts2)
            # Update parsed values
            # url_parts = urlparse(url)

    url_file = None
    local_file = None
    # noinspection broad-exception
    try:
        logger.debug(f"Fetching URL {url}")
        url_file = urlopen(url)
        http_result = url_file.getcode()
        if http_result and http_result != 200:
            logger.info("could not access %s (%s)", url, http_result)
            return None

        if dest:
            with smart_open(dest, "wb") as dest_file:
                shutil.copyfileobj(url_file, dest_file)
            return dest

        if temporary_file:
            # Have temporary file use the same suffix
            suffix = "".join(os.path.basename(url_parts.path).partition(".")[1:])
            local_file = NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False)
            logger.debug("saving to " + local_file.name)
            shutil.copyfileobj(url_file, local_file)
            local_file.close()
            return local_file.name

    except Exception:
        logger.debug(traceback.format_exc())
        if local_file:
            os.unlink(local_file.name)
            raise
    finally:
        if url_file:
            url_file.close()

    return None


def wrap_degrees(angle_deg: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle into 0 =< angle < 360"""
    return angle_deg - np.floor(angle_deg / 360) * 360


def wrap_degrees_pm180(
    angle_deg: float | np.ndarray,
) -> float | np.ndarray:
    """Wrap angle into -180 < angle <= 180"""
    return wrap_degrees(angle_deg + 180) - 180


# Initialise
try:
    auroraplot_custom = importlib.import_module("auroraplot_custom")
except ImportError:
    # No custom module
    logger.debug("auroraplot_custom.py not found")
    auroraplot_custom = {}


# Warn if timezone not GMT/UTC. Test by comparing two identical times,
# one with a timezone and one without. Repeat the test for a date six
# months later since DST is in operation in July for N hemisphere and
# January for S hemisphere.
if np.datetime64("2000-01-01T00:00:00") != np.datetime64("2000-01-01T00:00:00") or np.datetime64(
    "2000-07-01T00:00:00"
) != np.datetime64("2000-07-01T00:00:00"):
    # If this warning annoys you then set the timezone or use
    # warnings.filterwarnings() to ignore it.
    message = "Timezone is not UTC or GMT. Times defined without " + "timezone information will use local timezone"
    warnings.warn(message)
