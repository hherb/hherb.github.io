require 'json'
require 'net/http'
require 'tempfile'
require 'time'
require 'uri'
require 'yaml'

module GitHubActivity
  class RequestError < StandardError; end

  module_function

  def get_json(path, missing: nil)
    uri = URI("https://api.github.com#{path}")
    request = Net::HTTP::Get.new(uri)
    request['Accept'] = 'application/vnd.github+json'
    request['User-Agent'] = 'hherb-devlog'
    token = ENV['GH_TOKEN']
    request['Authorization'] = "Bearer #{token}" unless token.to_s.empty?

    response = Net::HTTP.start(uri.host, uri.port, use_ssl: true, open_timeout: 5, read_timeout: 10) do |http|
      http.request(request)
    end
    return nil if response.code == missing
    raise RequestError, "#{path} returned HTTP #{response.code}" unless response.is_a?(Net::HTTPSuccess)

    JSON.parse(response.body)
  rescue Timeout::Error, SocketError, SystemCallError, OpenSSL::SSL::SSLError, EOFError, JSON::ParserError => error
    raise RequestError, "#{path} failed (#{error.class})"
  end

  def latest(repository, title)
    slug = repository[%r{\Ahttps://github\.com/([\w.-]+/[\w.-]+)\z}, 1]
    raise ArgumentError, "Expected a GitHub repository URL for #{title}" unless slug

    path = "/repos/#{slug}"
    release = get_json("#{path}/releases/latest", missing: '404')
    commit = get_json("#{path}/commits?per_page=1", missing: '409')&.first

    release_update = if release
      tag = release.fetch('tag_name')
      name = release['name'].to_s.strip
      release_url = "#{repository}/releases/tag/#{URI.encode_www_form_component(tag)}"
      activity('Release', release.fetch('published_at'), name.empty? ? tag : name, release_url)
    end

    commit_update = if commit
      sha = commit.fetch('sha')
      details = commit.fetch('commit')
      pull = get_json("#{path}/commits/#{sha}/pulls")
        .select { |item| item['merged_at'] }
        .max_by { |item| item.fetch('merged_at') }

      if pull
        activity('Merged PR', pull.fetch('merged_at'), pull.fetch('title'), "#{repository}/pull/#{pull.fetch('number')}")
      else
        summary = details.fetch('message').lines.first.to_s.strip
        summary = sha[0, 7] if summary.empty?
        activity('Commit', details.fetch('committer').fetch('date'), summary, "#{repository}/commit/#{sha}")
      end
    end

    update = [release_update, commit_update].compact.max_by { |item| item.fetch('timestamp') }
    update&.merge('project' => title, 'repository' => repository)
  end

  def activity(kind, timestamp, summary, url)
    {
      'kind' => kind,
      'timestamp' => Time.iso8601(timestamp).utc.iso8601,
      'summary' => summary.to_s.split.join(' '),
      'url' => url
    }
  end

  def refresh(data_dir)
    entries = YAML.safe_load_file(File.join(data_dir, 'projects.yml')).fetch('entries')
    output = File.join(data_dir, 'github_activity.json')
    existing_json = File.read(output) if File.file?(output)
    previous = existing_json ? JSON.parse(existing_json) : {}
    failures = 0
    snapshot = {}

    entries.each do |key, project|
      repository = project.fetch('repository')
      begin
        update = latest(repository, project.fetch('title'))
        snapshot[key] = update if update
      rescue RequestError => error
        failures += 1
        warn "#{key}: #{error.message}"
        cached = previous[key]
        snapshot[key] = cached if cached && cached['repository'] == repository
      end
    end

    abort 'Could not refresh any project activity' if failures.positive? && failures == entries.size

    json = JSON.pretty_generate(snapshot) + "\n"
    return if existing_json == json

    Tempfile.create(['github-activity', '.json'], data_dir) do |file|
      file.write(json)
      file.close
      File.rename(file.path, output)
    end
  end
end

GitHubActivity.refresh(File.expand_path('../_data', __dir__)) if $PROGRAM_NAME == __FILE__
